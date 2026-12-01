"""PPR lists from cloverleaf, and the listwise losses trained on them."""
import pytest
import torch

from ep_gpu import EPLoss, ListSample, Negatives, PprLists, data
from ep_gpu.ppr import ppr_lists
from ep_gpu.train import Config, build_lists, check, node_embeddings, train

LISTWISE = {"listnet": EPLoss.listnet, "listmle": EPLoss.listmle, "approxndcg": EPLoss.approxndcg,
            "lambdarank": EPLoss.lambdarank}


def negatives(pool):
    return Negatives.pool(16) if pool else Negatives.sampled(3)


@pytest.fixture
def cliques(tmp_path):
    """Two 10-node cliques joined by one edge, as an edge file and the graph loaded from it."""
    lines = [f"n\t{c * 10 + a}\tn\t{c * 10 + b}\t1"
             for c in range(2) for a in range(10) for b in range(a + 1, 10)]
    lines.append("n\t0\tn\t10\t1")
    path = tmp_path / "cliques.edges"
    path.write_text("\n".join(lines) + "\n")
    return str(path), data.load(str(path))


def separation(emb):
    e = torch.nn.functional.normalize(emb, dim=1)
    d = 1 - e @ e.T
    off = ~torch.eye(10, dtype=torch.bool)
    return float(d[:10, 10:].mean() - torch.cat([d[:10, :10][off], d[10:, 10:][off]]).mean())


def test_lists_are_normalised_and_stay_in_the_clique(cliques):
    path, graph = cliques
    lists = ppr_lists(path, graph, k=5, walks=500, steps=0.5)
    assert lists.nodes.shape == (20, 5) and lists.nodes.dtype == graph.adj_idx.dtype
    assert torch.allclose(lists.weights.sum(1), torch.ones(20), atol=1e-5)
    assert (lists.weights[:, :-1] >= lists.weights[:, 1:]).all()
    own = torch.arange(20)[:, None]
    assert (lists.nodes != own).all()
    same_clique = (lists.nodes // 10) == (own // 10)
    assert same_clique.float().mean() > 0.9


def test_other_type_only_keeps_the_other_type(tmp_path):
    path = tmp_path / "bipartite.edges"
    path.write_text("".join(f"q\t{i}\tp\t{j}\t1\n" for i in range(6) for j in range(i, i + 3)))
    graph = data.load(str(path))
    lists = ppr_lists(str(path), graph, k=3, walks=500, steps=0.5, other_type_only=True)
    types = [graph.node_types[i] for i in range(graph.num_nodes)]
    for v in range(graph.num_nodes):
        listed = lists.nodes[v][lists.weights[v] > 0].tolist()
        assert listed and all(types[u] != types[v] for u in listed)


@pytest.mark.parametrize("loss", ["listnet", "listmle", "approxndcg", "lambdarank"])
@pytest.mark.parametrize("pool_negatives", [False, True])
def test_listwise_losses_learn_the_cliques(cliques, loss, pool_negatives):
    path, graph = cliques
    cfg = Config(dims=16, passes=40, batch_size=8, alpha=0.05,
                 loss=LISTWISE[loss](0.1, PprLists(k=5, walks=500, steps=0.5), negatives(pool_negatives)),
                 valid_pct=0.0, device="cpu", seed=3)
    lists = build_lists(path, graph, cfg, log=lambda m: None)
    model = train(graph, cfg, log=lambda m: None, lists=lists)
    assert separation(node_embeddings(model, graph)) > 0.3


def test_listwise_attention_trains(cliques):
    path, graph = cliques
    cfg = Config(dims=16, passes=5, batch_size=8, alpha=0.05,
                 loss=EPLoss.listnet(0.1, PprLists(k=5, walks=200, steps=0.5), Negatives.pool(16)),
                 attention_heads=2, device="cpu", seed=3, valid_pct=0.2)
    train(graph, cfg, log=lambda m: None, lists=build_lists(path, graph, cfg, log=lambda m: None))


def test_listwise_loss_needs_lists(cliques):
    loss = EPLoss.listnet(0.1, PprLists(k=3, walks=10, steps=0.5), Negatives.sampled(2))
    with pytest.raises(ValueError):
        train(cliques[1], Config(dims=4, passes=1, loss=loss, device="cpu"), log=lambda m: None)


def test_lists_are_built_with_the_trainers_seed_plus_one(cliques):
    """As cloverleaf's own trainer builds them, so both train on the same lists."""
    path, graph = cliques
    o = PprLists(k=5, walks=100, steps=0.5, beta=0.5, compression=2.0)
    cfg = Config(loss=EPLoss.listnet(0.1, o, Negatives.sampled(2)), seed=40)
    built = build_lists(path, graph, cfg, log=lambda m: None)
    direct = ppr_lists(path, graph, 5, 100, 0.5, 0.5, 2.0, False, False, 41)
    assert torch.equal(built.nodes, direct.nodes) and torch.equal(built.weights, direct.weights)
    other = ppr_lists(path, graph, 5, 100, 0.5, 0.5, 2.0, False, False, 40)
    assert not torch.equal(other.weights, direct.weights)


@pytest.mark.parametrize("make", [
    lambda: EPLoss.listnet(0.0, PprLists(5, 10, 0.5), Negatives.sampled(2)),          # temperature
    lambda: EPLoss.listnet(float("nan"), PprLists(5, 10, 0.5), Negatives.sampled(2)),
    lambda: EPLoss.listmle(0.1, PprLists(5, 10, 0.5), 3),                              # untyped negatives
    lambda: EPLoss.lambdarank(0.1, "lists", Negatives.sampled(2)),
    lambda: EPLoss.approxndcg(0.1, PprLists(5, 10, 0.5), Negatives.sampled(2), sample=3),
    lambda: EPLoss.listnet(0.1, PprLists(5, 10, 0.5), Negatives.sampled(2), sample=ListSample.by_weight(6)),
    lambda: ListSample.uniform(0),
    lambda: Negatives.sampled(0),
    lambda: Negatives.pool(0),
    lambda: PprLists(0, 10, 0.5),
    lambda: PprLists(5, 0, 0.5),
    lambda: PprLists(5, 10, 2.5),
    lambda: PprLists(5, 10, 0.0),
])
def test_invalid_listwise_settings_cant_be_built(make):
    with pytest.raises(ValueError):
        make()


def test_listwise_losses_take_no_hard_negatives():
    loss = EPLoss.listnet(0.1, PprLists(5, 10, 0.5), Negatives.sampled(2))
    check(Config(loss=loss))
    for bad in (dict(hard_negatives=1), dict(nearest_negatives=1)):
        with pytest.raises(ValueError):
            check(Config(loss=loss, **bad))


def test_subsample_draws_a_renormalised_subset_in_list_order():
    from ep_gpu.ppr import subsample
    nodes = torch.arange(24).view(2, 12)
    weights = torch.tensor([[0.3, 0.2, 0.1, 0.1, 0.1, 0.05, 0.05, 0.04, 0.03, 0.02, 0.01, 0.0],
                            [0.6, 0.4] + [0.0] * 10])
    g = torch.Generator().manual_seed(0)
    for by_weight in (True, False):
        for _ in range(20):
            drawn, w = subsample(nodes, weights, 4, by_weight, g)
            assert drawn.shape == (2, 4)
            assert set(drawn[0].tolist()) <= set(range(11))           # never the zero-weight padding
            assert len(set(drawn[0].tolist())) == 4, "without replacement"
            assert (drawn[0][:-1] < drawn[0][1:]).all(), "in the list's order, ties included"
            assert torch.allclose(w.sum(1), torch.ones(2))
            assert drawn[1, :2].tolist() == [12, 13] and (w[1, 2:] == 0).all()   # short rows keep all
            original = dict(zip(nodes[0].tolist(), weights[0].tolist()))
            ratio = torch.tensor([original[n] for n in drawn[0].tolist()]) / w[0]
            assert torch.allclose(ratio, ratio[0].expand(4))           # same proportions as the list


def test_weighted_subsampling_favours_heavy_entries_and_uniform_does_not():
    from ep_gpu.ppr import subsample
    weights = torch.tensor([[0.9] + [0.1 / 9] * 9]).expand(2000, 10)
    nodes = torch.arange(10).expand(2000, 10)
    g = torch.Generator().manual_seed(1)
    heavy = lambda by_weight: float((subsample(nodes, weights, 1, by_weight, g)[0] == 0).float().mean())
    assert heavy(True) > 0.85
    assert abs(heavy(False) - 0.1) < 0.03


def test_fixed_odd_walks_on_a_bipartite_graph_end_on_the_other_side(tmp_path):
    path = tmp_path / "bipartite.edges"
    path.write_text("".join(f"q\t{i}\tp\t{j}\t1\n" for i in range(6) for j in range(i, i + 3)))
    graph = data.load(str(path))
    lists = ppr_lists(str(path), graph, k=6, walks=500, steps=3)
    for v in range(graph.num_nodes):
        listed = lists.nodes[v][lists.weights[v] > 0].tolist()
        assert listed and all(graph.node_types[u] != graph.node_types[v] for u in listed)


@pytest.mark.parametrize("sample", [ListSample.by_weight(3), ListSample.uniform(3)])
def test_subsampled_lists_learn_the_cliques(cliques, sample):
    path, graph = cliques
    cfg = Config(dims=16, passes=40, batch_size=8, alpha=0.05,
                 loss=EPLoss.listnet(0.1, PprLists(k=9, walks=500, steps=3), Negatives.pool(16), sample=sample),
                 valid_pct=0.0, device="cpu", seed=3)
    model = train(graph, cfg, log=lambda m: None, lists=build_lists(path, graph, cfg, log=lambda m: None))
    assert separation(node_embeddings(model, graph)) > 0.3


def test_sampled_negatives_that_are_the_nodes_own_positives_dont_count(cliques, monkeypatch):
    """A random negative that is on the node's list is masked out of the loss."""
    import importlib
    from ep_gpu import losses, sampling
    trainer = importlib.import_module("ep_gpu.train")
    path, graph = cliques
    cfg = Config(dims=8, loss=EPLoss.listnet(0.1, PprLists(k=5, walks=200, steps=0.5), Negatives.sampled(4)),
                 valid_pct=0.0, device="cpu")
    lists = build_lists(path, graph, cfg, log=lambda m: None)
    model, _, _ = trainer.build(cfg, graph.num_features, torch.device("cpu"))
    ctx = trainer.Context.build(graph, cfg, lists)
    nodes = torch.arange(graph.num_nodes)
    # Every node's "random" negatives: its first listed node, then three other nodes.
    forced = torch.stack([lists.nodes[:, 0], (nodes + 7) % 20, (nodes + 11) % 20, (nodes + 13) % 20], 1)
    monkeypatch.setattr(sampling, "random_negatives", lambda *a, **kw: forced)
    seen = {}
    real = losses.listnet
    monkeypatch.setattr(losses, "listnet", lambda p, w, n, passive: (seen.update(neg=n), real(p, w, n, passive))[1])
    trainer.listwise_loss(model, graph, nodes, cfg, torch.Generator().manual_seed(0), ctx)
    on_list = (forced[:, :, None] == lists.nodes[:, None, :]).any(2)
    assert on_list[:, 0].all()
    assert ((seen["neg"] == losses.MASKED) == on_list).all()


@pytest.mark.parametrize("loss", ["listnet", "approxndcg", "lambdarank"])
@pytest.mark.parametrize("pool_negatives", [False, True])
def test_listwise_losses_train_with_negative_types(tmp_path, loss, pool_negatives):
    """Two markets of queries and products; each side draws only the other side as negatives.
    Each query's nearest products are then its own market's."""
    path = tmp_path / "m.edges"
    path.write_text("".join(f"query\tq{c}-{i}\tproduct\tp{c}-{j}\t1\n"
                            for c in range(2) for i in range(6) for j in range(6)))
    graph = data.load(str(path))
    cfg = Config(dims=8, passes=40, batch_size=8, alpha=0.05,
                 loss=LISTWISE[loss](0.1, PprLists(k=6, walks=300, steps=3), negatives(pool_negatives)),
                 negative_types="query=product;product=query", valid_pct=0.0, device="cpu", seed=3)
    lists = build_lists(str(path), graph, cfg, log=lambda m: None)
    model = train(graph, cfg, log=lambda m: None, lists=lists)
    X = torch.nn.functional.normalize(node_embeddings(model, graph), dim=1)
    types, names = graph.node_types, graph.node_names
    queries = [i for i, t in enumerate(types) if t == "query"]
    products = [i for i, t in enumerate(types) if t == "product"]
    right = 0
    for q in queries:
        sims = X[products] @ X[q]
        top = [products[j] for j in sims.topk(6).indices.tolist()]
        right += sum(names[p][1] == names[q][1] for p in top)
    assert right >= 0.85 * 6 * len(queries), f"{right} of {6 * len(queries)}"
