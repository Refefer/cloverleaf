import pytest
import torch

from ep_gpu import EPLoss, data, losses, sampling
import importlib
train_module = importlib.import_module("ep_gpu.train")
from ep_gpu.train import Config, Context, build, check, node_embeddings, train


def test_parse_negative_types():
    assert sampling.parse_negative_types("query=product; product=product,query") == \
        {"query": ["product"], "product": ["product", "query"]}
    for bad in ["", "query", "query=", "=product", "q=a;q=b"]:
        with pytest.raises(ValueError):
            sampling.parse_negative_types(bad)


def test_negative_types_pool_and_mask():
    types = ["query"] * 90 + ["product"] * 10            # products are rare
    nt = sampling.NegativeTypes(types, {"query": ["product"]}, "cpu")
    pool = nt.pool(100, torch.Generator().manual_seed(0))
    # Unmapped products may draw anything, so both types are pooled, in equal shares.
    assert (nt.type_of[pool] == nt.type_of[95]).sum() == 50
    allowed = nt.allowed_mask(torch.tensor([0, 95]), pool)
    assert (allowed[0] == (nt.type_of[pool] == nt.type_of[95])).all()      # a query: products only
    assert allowed[1].all()                                                 # a product: anything
    with pytest.raises(ValueError, match="not in the graph"):
        sampling.NegativeTypes(types, {"query": ["user"]}, "cpu")


def test_typed_negatives_draw_an_allowed_type_then_one_of_its_nodes():
    types = ["query"] * 90 + ["product"] * 8 + ["brand"] * 2      # brands are rare
    nt = sampling.NegativeTypes(types, {"query": ["product", "brand"]}, "cpu")
    queries = torch.arange(90).repeat(60)
    neg = nt.draw(queries, 4, torch.Generator().manual_seed(0))
    assert neg.shape == (len(queries), 4) and (neg >= 90).all()
    # Each allowed type is as likely as the other, however rare, and its nodes equally likely.
    assert abs((neg >= 98).float().mean().item() - 0.5) < 0.02
    share = torch.bincount(neg.flatten(), minlength=100)[90:98].float() / neg.numel()
    assert (share - 0.5 / 8).abs().max() < 0.01


def test_typed_negatives_are_never_the_anchor():
    types = ["query"] * 3 + ["product"] * 2
    nt = sampling.NegativeTypes(types, {"product": ["product"]}, "cpu")
    products = torch.tensor([3, 4]).repeat(500)
    neg = nt.draw(products, 3, torch.Generator().manual_seed(0))
    assert (neg != products[:, None]).all() and (neg >= 3).all()


def test_unmapped_anchor_types_draw_any_node():
    types = ["query"] * 6 + ["product"] * 2
    nt = sampling.NegativeTypes(types, {"query": ["product"]}, "cpu")
    products = torch.tensor([6, 7]).repeat(2000)
    neg = nt.draw(products, 2, torch.Generator().manual_seed(0))
    assert (neg != products[:, None]).all()
    # Uniform over the other seven nodes, not half queries and half products.
    assert abs((neg < 6).float().mean().item() - 6 / 7) < 0.02


def test_random_negatives_use_the_types_when_given():
    types = ["query"] * 5 + ["product"] * 5
    nt = sampling.NegativeTypes(types, {"query": ["product"], "product": ["query"]}, "cpu")
    graph = type("G", (), {"num_nodes": 10})()
    nodes = torch.arange(10).repeat(20)
    typed = sampling.random_negatives(graph, nodes, 3, nt, torch.Generator().manual_seed(0))
    assert ((typed >= 5) == (nodes[:, None] < 5)).all()
    free = sampling.random_negatives(graph, nodes, 3, None, torch.Generator().manual_seed(0))
    assert (free != nodes[:, None]).all() and set(free.flatten().tolist()) == set(range(10))


def test_pools_are_uniform_or_in_equal_shares_per_type():
    types = ["query"] * 90 + ["product"] * 10
    graph = type("G", (), {"num_nodes": 100})()
    pool = sampling.draw_pool(graph, 1000, "cpu", None, torch.Generator().manual_seed(0))
    assert abs((pool >= 90).float().mean().item() - 0.1) < 0.03
    nt = sampling.NegativeTypes(types, {"query": ["product"], "product": ["query"]}, "cpu")
    pool = sampling.draw_pool(graph, 1000, "cpu", nt, torch.Generator().manual_seed(0))
    assert (pool >= 90).sum() == 500


@pytest.fixture
def bipartite(tmp_path):
    """Two groups of queries, each clicking its own group of products."""
    path = tmp_path / "g.edges"
    with open(path, "w") as f:
        for g in range(2):
            for q in range(8):
                for p in range(6):
                    f.write(f"query\tq{g}_{q}\tproduct\tp{g}_{p}\t1\n")
    return data.load(str(path))


@pytest.mark.parametrize("geometry, negatives, kwargs", [
    ("euclidean", 2, dict(nearest_negatives=2, negative_pool=16)),
    ("poincare", 2, dict(nearest_negatives=2, negative_pool=16, curvature=0.3)),
    ("euclidean", 3, dict(negative_types="query=product;product=query")),
    ("poincare", 2, dict(nearest_negatives=2, negative_pool=16, negative_types="query=product")),
    ("euclidean", 2, dict(nearest_negatives=2, negative_pool=16, random_negatives_from_pool=False)),
    ("poincare", 2, dict(nearest_negatives=2, negative_pool=16, random_negatives_from_pool=False,
                         negative_types="query=product;product=query", curvature=0.3)),
    ("euclidean", 3, dict(hard_negatives=2)),
])
def test_mixed_and_typed_negatives_separate_the_groups(bipartite, geometry, negatives, kwargs):
    cfg = Config(dims=8, passes=40, batch_size=4, alpha=0.1, loss=EPLoss.starspace(0.5, negatives),
                 geometry=geometry, valid_pct=0.0, seed=2017, device="cpu", **kwargs)
    model = train(bipartite, cfg, log=lambda m: None)
    X = node_embeddings(model, bipartite)
    names = bipartite.node_names
    group = torch.tensor([int(n[1]) for n in names])
    is_query = torch.tensor([t == "query" for t in bipartite.node_types])
    S = model.space.pairwise_similarity(X[is_query], X[~is_query])
    same = group[is_query][:, None] == group[~is_query][None, :]
    assert S[same].mean() > S[~same].mean()


@pytest.mark.parametrize("bad", [
    dict(negative_types="query"),                                          # not ANCHOR=TYPES
    dict(negative_types="query=product", hard_negatives=1),               # walks ignore types
    dict(hard_negatives=1, nearest_negatives=1),
    dict(negative_pool=8),                                                 # only with nearest_negatives
    dict(random_negatives_from_pool=True),                                 # likewise
    dict(random_negatives_from_pool=False, hard_negatives=1),
    dict(nearest_negatives=4, negative_pool=2),
    dict(nearest_negatives=0),
    dict(nearest_negatives=2, loss=EPLoss.rank(0.5, 1)),                   # margin and StarSpace only
    dict(hard_negatives=-1),
])
def test_negative_settings_are_validated(bad):
    with pytest.raises(ValueError):
        check(Config(**{"loss": EPLoss.starspace(0.5, 1), **bad}))


def nearest_setup(bipartite, monkeypatch, pool, k, negative_types=None):
    """One batch's reconstruction loss with a fixed pool, recording the negatives it embedded
    and the mask the loss got."""
    cfg = Config(dims=8, loss=EPLoss.starspace(0.5, 2), nearest_negatives=k, negative_pool=len(pool),
                 random_negatives_from_pool=False, negative_types=negative_types, valid_pct=0.0, device="cpu")
    model, _, _ = build(cfg, bipartite.num_features, torch.device("cpu"))
    ctx = Context.build(bipartite, cfg)
    monkeypatch.setattr(sampling, "draw_pool", lambda *a, **kw: torch.tensor(pool))
    seen = {}
    real = losses.starspace

    def starspace(t, h, hu, gamma, space, valid=None):
        seen["valid"], seen["hu"] = valid, hu
        return real(t, h, hu, gamma, space, valid)
    embedded = []
    real_embed = train_module._embed_nodes
    monkeypatch.setattr(losses, "starspace", starspace)
    monkeypatch.setattr(train_module, "_embed_nodes",
                        lambda m, g, ids, *a, **kw: (embedded.append(ids.clone()), real_embed(m, g, ids, *a, **kw))[1])
    nodes = torch.arange(bipartite.num_nodes)
    per_node, has = train_module.reconstruction_loss(model, bipartite, nodes, cfg, torch.Generator().manual_seed(0), ctx)
    return nodes, embedded[-1], seen["valid"], per_node


def test_nearest_negatives_leave_out_the_anchor_its_neighbours_and_other_types(bipartite, monkeypatch):
    g = bipartite
    keys = sampling.edge_keys(g)
    nodes, neg, valid, _ = nearest_setup(g, monkeypatch, list(range(g.num_nodes)), 3, "query=product")
    assert neg.shape == (g.num_nodes, 5) and valid[:, :2].all(), "two random negatives, then three nearest"
    hard = neg[:, 2:]
    ok = valid[:, 2:]
    assert ok.all(), "the pool has enough eligible nodes for everyone"
    assert (hard != nodes[:, None]).all()
    assert not sampling.are_neighbours(keys, g.num_nodes, nodes, hard).any()
    is_query = torch.tensor([t == "query" for t in g.node_types])
    assert torch.tensor([g.node_types[i] == "product" for i in hard[is_query].flatten().tolist()]).all()
    assert (hard.sort(1).values.diff(dim=1) != 0).all(), "distinct pool nodes"


def test_nearest_negatives_are_masked_when_the_pool_runs_short(bipartite, monkeypatch):
    g = bipartite
    q0, other_group_product = g.node_id("query", "q0_0"), g.node_id("product", "p1_0")
    own_product = g.node_id("product", "p0_0")
    # The pool: the anchor itself, one of its neighbours and one eligible node.
    nodes, neg, valid, per_node = nearest_setup(g, monkeypatch, [q0, own_product, other_group_product], 2)
    row = valid[q0, 2:].tolist()
    assert row == [True, False], "one eligible pool node, so one of the two slots is padding"
    assert neg[q0, 2].item() == other_group_product
    assert torch.isfinite(per_node).all()


def pooled_setup(bipartite, monkeypatch, pool, k, count=3, negative_types=None):
    """One batch's reconstruction loss with random negatives from a fixed pool, recording every
    embedding call, the negatives' vectors and the mask the loss got."""
    cfg = Config(dims=8, loss=EPLoss.starspace(0.5, count), nearest_negatives=k, negative_pool=len(pool),
                 negative_types=negative_types, valid_pct=0.0, device="cpu")
    model, _, _ = build(cfg, bipartite.num_features, torch.device("cpu"))
    ctx = Context.build(bipartite, cfg)
    monkeypatch.setattr(sampling, "draw_pool", lambda *a, **kw: torch.tensor(pool))
    seen, embedded = {}, []
    real, real_embed = losses.starspace, train_module._embed_nodes

    def starspace(t, h, hu, gamma, space, valid=None):
        seen["valid"], seen["hu"] = valid, hu
        return real(t, h, hu, gamma, space, valid)

    def embed(m, g, ids, *a, **kw):
        out = real_embed(m, g, ids, *a, **kw)
        embedded.append((ids.clone(), out))
        return out
    monkeypatch.setattr(losses, "starspace", starspace)
    monkeypatch.setattr(train_module, "_embed_nodes", embed)
    nodes = torch.arange(bipartite.num_nodes)
    per_node, _ = train_module.reconstruction_loss(model, bipartite, nodes, cfg, torch.Generator().manual_seed(0), ctx)
    # Two embeddings, both of the pool: one to choose the nearest, one for the loss.
    assert [ids.tolist() for ids, _ in embedded] == [[pool], [pool]], "nothing but the pool is embedded as a negative"
    slots = embedded[-1][1][0]
    # Which slot each negative is: its vector is that slot's row of the one loss embedding.
    match = (seen["hu"][:, :, None, :] == slots[None, None, :, :]).all(-1)
    assert (match.sum(-1) >= 1).all(), "every negative is a row of the shared embedding"
    return nodes, torch.tensor(pool)[match.float().argmax(-1)], seen["valid"], per_node


def test_pooled_random_negatives_are_usable_pool_slots_embedded_once(bipartite, monkeypatch):
    g = bipartite
    nodes, neg, valid, per_node = pooled_setup(g, monkeypatch, list(range(g.num_nodes)), 2, count=3,
                                               negative_types="query=product")
    assert neg.shape == (g.num_nodes, 5) and valid.all(), "three random negatives, then two nearest"
    random = neg[:, :3]
    assert (random != nodes[:, None]).all(), "never the anchor itself"
    is_query = torch.tensor([t == "query" for t in g.node_types])
    assert torch.tensor([g.node_types[i] == "product" for i in random[is_query].flatten().tolist()]).all()
    # Random negatives may be neighbours, as ones drawn from the graph may; nearest ones aren't.
    keys = sampling.edge_keys(g)
    assert not sampling.are_neighbours(keys, g.num_nodes, nodes, neg[:, 3:]).any()
    assert torch.isfinite(per_node).all()


def test_pooled_random_negatives_cover_the_usable_slots_evenly(bipartite):
    usable = torch.tensor([[True, False, True, True], [False, False, False, True], [False] * 4])
    picks, drew = sampling.pick_slots(usable, 3000, torch.Generator().manual_seed(1))
    assert drew.tolist() == [True, True, False]
    share = torch.bincount(picks[0], minlength=4) / 3000
    assert share[1] == 0 and ((share[[0, 2, 3]] - 1 / 3).abs() < 0.03).all()
    assert (picks[1] == 3).all()


def test_pooled_random_negatives_are_masked_when_an_anchor_has_no_slot(bipartite, monkeypatch):
    g = bipartite
    q0, q1 = g.node_id("query", "q0_0"), g.node_id("query", "q0_1")
    other_group_product = g.node_id("product", "p1_0")
    # Queries and products may only draw products, and the pool holds one: every other node gets
    # it as each of its random negatives.
    nodes, neg, valid, per_node = pooled_setup(g, monkeypatch, [q0, other_group_product], 1, count=2,
                                               negative_types="query=product;product=product")
    assert valid[q0].tolist() == [True, True, True] and (neg[q0] == other_group_product).all()
    assert valid[q1].tolist() == [True, True, True]
    # The pool's only product has no slot it may use: itself is the only product.  All masked.
    assert valid[other_group_product].tolist() == [False, False, False]
    assert torch.isfinite(per_node).all()


def test_masked_negative_slots_add_nothing_to_the_loss():
    torch.manual_seed(0)
    t, h, hu = torch.randn(3, 4), torch.randn(3, 4), torch.randn(3, 5, 4)
    valid = torch.tensor([[True] * 5, [True, True, False, False, False], [True] + [False] * 4])
    for fn in (losses.margin, losses.starspace):
        masked = fn(t, h, hu, 1.0, valid=valid)
        for row, n in enumerate([5, 2, 1]):
            assert torch.allclose(masked[row], fn(t[row:row + 1], h[row:row + 1], hu[row:row + 1, :n], 1.0)[0])
