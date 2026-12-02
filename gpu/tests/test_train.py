import importlib
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from ep_gpu import EPLoss, ListSample, LossWeighting, Negatives, Optimizer, PprLists, data, sampling, spec
from ep_gpu.train import (Config, Context, build, check, embed_feature_sets, export, from_settings, learning_rate,
                          load_settings, node_embeddings, node_losses, noise_scale, settings, train, weigh)

trainer = importlib.import_module("ep_gpu.train")


@pytest.fixture
def two_cliques(tmp_path):
    """Two 10-node cliques joined by one edge; every node's only feature is its id."""
    lines = []
    for c in range(2):
        for a in range(10):
            for b in range(a + 1, 10):
                lines.append(f"n\t{c * 10 + a}\tn\t{c * 10 + b}\t1")
    lines.append("n\t0\tn\t10\t1")
    path = tmp_path / "cliques.edges"
    path.write_text("\n".join(lines) + "\n")
    return data.load(str(path))


def separation(emb):
    """Mean distance to the other clique minus mean distance within a node's own clique."""
    e = torch.nn.functional.normalize(emb, dim=1)
    d = 1 - e @ e.T
    within = torch.cat([d[:10, :10][~torch.eye(10, dtype=torch.bool)], d[10:, 10:][~torch.eye(10, dtype=torch.bool)]])
    across = d[:10, 10:].flatten()
    return float(across.mean() - within.mean())


def config(**kwargs):
    """Small, deterministic settings for these tests."""
    return Config(**{**dict(dims=16, batch_size=8, alpha=0.05, valid_pct=0.0, device="cpu", seed=3), **kwargs})


quiet = lambda m: None


def test_defaults_are_cloverleafs():
    cfg = Config()
    assert (cfg.alpha, cfg.batch_size, cfg.dims, cfg.passes, cfg.valid_pct, cfg.seed) == (0.9, 50, 100, 100, 0.1, 20222022)
    assert cfg.loss == EPLoss.margin(1.0, 1) and cfg.optimizer == Optimizer.adam()
    assert (cfg.lr_schedule, cfg.init, cfg.update_frequency, cfg.geometry) == ("cosine", "unit", "batch", "euclidean")
    assert cfg.dense_alpha == 1e-3 and cfg.noise == 0.0 and cfg.loss_weighting is None
    assert cfg.max_nodes is None and cfg.max_features is None and cfg.attention_heads is None
    assert cfg.hard_negatives == 0 and cfg.nearest_negatives is None and cfg.negative_types is None
    assert trainer.negative_pool(cfg) == 2048


@pytest.mark.parametrize("heads,loss", [(None, EPLoss.margin(1.0, 3)), (None, EPLoss.starspace(0.5, 3)),
                                        (None, EPLoss.rankspace(0.5, 3)), (None, EPLoss.contrastive(0.9, 0.1, 3)),
                                        (None, EPLoss.ppr(1.0, 3, 0.5)), (2, EPLoss.margin(1.0, 3))])
def test_learns_the_cliques(two_cliques, heads, loss):
    before = separation(node_embeddings(train(two_cliques, config(passes=0), quiet), two_cliques))
    cfg = config(passes=60, loss=loss, attention_heads=heads)
    after = separation(node_embeddings(train(two_cliques, cfg, quiet), two_cliques))
    assert after > before + 0.3 and after > 0.3, (before, after)


@pytest.mark.parametrize("kwargs", [
    dict(max_nodes=3, max_features=0.5, weighted_neighbor_sampling=True, weighted_neighbor_averaging=True),
    dict(max_nodes=0.3, max_features=2),
    dict(max_nodes=3, attention_heads=2, embedding_dropout=0.2, attention_dropout=0.2),
    dict(optimizer=Optimizer.adamw(0.01), noise=0.01, loss_weighting=LossWeighting.Log()),
    dict(update_frequency="epoch", noise=0.01, loss_weighting=LossWeighting.Exponential(0.5),
         optimizer=Optimizer.adamw(0.01)),
    dict(hard_negatives=2, loss=EPLoss.margin(1.0, 3)),
])
def test_options_train(two_cliques, kwargs):
    lines = []
    model = train(two_cliques, config(dims=8, passes=3, batch_size=4, valid_pct=0.1, **kwargs), lines.append)
    assert torch.isfinite(node_embeddings(model, two_cliques)).all()
    assert len(lines) == 3 and all("valid" in line for line in lines)


def test_export_round_trips_and_mean_pooling_matches_the_feature_table(two_cliques, tmp_path):
    cfg = config(dims=8, passes=2, batch_size=4)
    model = train(two_cliques, cfg, quiet)
    prefix = str(tmp_path / "ep")
    export(model, two_cliques, cfg, prefix)
    assert not os.path.exists(prefix + ".pt")

    def read(path):
        rows = {}
        for line in open(path):
            t, n, e = line.rstrip("\n").split("\t")
            rows[(t, n)] = np.array([float(x) for x in e.strip("[]").split(",")])
        return rows
    nodes, feats = read(prefix + ".node-embeddings"), read(prefix + ".feature-embeddings")
    assert len(nodes) == two_cliques.num_nodes
    # Each node's only feature is ("node", id): its embedding is that feature's row.
    for v, (t, n) in enumerate(zip(two_cliques.node_types, two_cliques.node_names)):
        assert np.allclose(nodes[(t, n)], feats[("node", str(v))], atol=1e-6)
    # embed_feature_sets reproduces a node from its features, and skips unknown ones.
    index = two_cliques.feature_index()
    again = embed_feature_sets(model, index, [[("node", "3"), ("node", "nope")]])
    assert np.allclose(again[0].numpy(), nodes[("n", "3")], atol=1e-6)
    # The settings file records the configuration, and reads back as it.
    assert load_settings(prefix + ".settings.json") == cfg


def test_attention_reconstruction_is_the_weighted_mean_of_the_neighbours_own_embeddings(two_cliques):
    from ep_gpu.model import EPModel
    m = EPModel(two_cliques.num_features, 8, attention_heads=2, seed=0)
    torch.nn.init.normal_(m.pool.out.weight)
    around, w = sampling.neighbour_weights(two_cliques, torch.tensor([0, 5]))
    fidx, fmask, w, _ = sampling.node_set_features(two_cliques, around, w)
    per_neighbour = m.embed_groups([(fidx, fmask.float())])[0].view(2, w.shape[1], -1)
    expected = (per_neighbour * w[..., None]).sum(1) / w.sum(1, keepdim=True)
    assert torch.allclose(m.reconstruct(per_neighbour, w), expected, atol=1e-6)


def test_attention_weights_use_their_own_learning_rate(two_cliques, monkeypatch):
    seen = []
    real_adam = torch.optim.Adam

    class Spy(real_adam):
        def step(self, *a, **k):
            seen.append(self.param_groups[0]["lr"])
            return super().step(*a, **k)
    monkeypatch.setattr(torch.optim, "Adam", Spy)
    cfg = config(dims=8, passes=1, batch_size=10, alpha=0.5, dense_alpha=0.001, lr_schedule="constant",
                 attention_heads=2)
    train(two_cliques, cfg, quiet)
    assert seen and all(abs(r - 0.001) < 1e-12 for r in seen)


def test_attention_weights_follow_the_schedules_multiplier(two_cliques, monkeypatch):
    seen = []
    real_adam = torch.optim.Adam

    class Spy(real_adam):
        def step(self, *a, **k):
            seen.append(self.param_groups[0]["lr"])
            return super().step(*a, **k)
    monkeypatch.setattr(torch.optim, "Adam", Spy)
    cfg = config(dims=8, passes=5, batch_size=4, alpha=0.5, dense_alpha=0.01, attention_heads=2)
    train(two_cliques, cfg, quiet)
    expected = [0.01 * learning_rate("cosine", 0.5, step, 25) / 0.5 for step in range(1, 26)]
    # A batch in which no node had a loss takes no step, so some updates may be missing.
    assert 15 < len(seen) <= 25 and seen[0] == pytest.approx(expected[0])
    remaining = iter(expected)
    assert all(any(abs(rate - e) < 1e-12 for e in remaining) for rate in seen), "in the schedule's order"


@pytest.mark.parametrize("optimizer,table_dtype", [
    (Optimizer.rowwise_adam(), "float32"), (Optimizer.rowwise_adagrad(), "float32"),
    (Optimizer.rowwise_adagrad(), "bfloat16"), (Optimizer.adam(), "bfloat16"), (Optimizer.adamw(0.001), "float32")])
def test_optimizers_and_table_types_learn(two_cliques, optimizer, table_dtype):
    cfg = config(passes=60, loss=EPLoss.margin(1.0, 3), optimizer=optimizer, table_dtype=table_dtype)
    model = train(two_cliques, cfg, quiet)
    assert model.features.weight.dtype == (torch.bfloat16 if table_dtype == "bfloat16" else torch.float32)
    assert separation(node_embeddings(model, two_cliques).float()) > 0.3


@pytest.mark.parametrize("negatives", [Negatives.sampled(3), Negatives.pool(16)])
@pytest.mark.parametrize("mask_neighbours", [False, True])
def test_infonce_trains(two_cliques, negatives, mask_neighbours):
    cfg = config(passes=40, loss=EPLoss.infonce(0.1, negatives, mask_neighbours))
    assert separation(node_embeddings(train(two_cliques, cfg, quiet), two_cliques)) > 0.3


@pytest.mark.parametrize("heads", [None, 2])
def test_offset_features_start_at_zero_and_learn(tmp_path, heads):
    edges = tmp_path / "g.edges"
    edges.write_text("".join(f"q\tq{i}\tp\tp{(i + j) % 6}\t1\n" for i in range(6) for j in range(2)))
    feats = tmp_path / "g.features"
    feats.write_text("".join(f"q\tq{i}\tw{i} w{(i + 1) % 6}\np\tp{i}\tw{i} t{i}\n" for i in range(6)))
    g = data.load(str(edges), str(feats), shared_namespace="feat")
    offsets = g.zero_init
    shared = torch.tensor([i for i, (ns, _) in enumerate(g.feature_keys) if ns == "feat"])
    start = train(g, config(dims=8, passes=0, attention_heads=heads), quiet)
    assert (start.features.weight[offsets] == 0).all()
    assert (start.features.weight[shared].float().norm(dim=1) > 0.5).all()
    model = train(g, config(dims=8, passes=5, batch_size=4, loss=EPLoss.margin(1.0, 2), attention_heads=heads), quiet)
    assert (model.features.weight[offsets].float().norm(dim=1) > 0).any()
    assert torch.isfinite(node_embeddings(model, g)).all()


# Updates.

@pytest.mark.parametrize("heads", [None, 2])
def test_epoch_updates_equal_batch_updates_with_one_batch_per_pass(two_cliques, heads):
    common = dict(dims=8, passes=3, batch_size=64, alpha=0.1, loss=EPLoss.margin(1.0, 2), attention_heads=heads,
                  optimizer=Optimizer.rowwise_adagrad(), seed=5)
    batch = train(two_cliques, config(**common), quiet)
    epoch = train(two_cliques, config(**common, update_frequency="epoch"), quiet)
    for a, b in zip(batch.state_dict().values(), epoch.state_dict().values()):
        assert torch.allclose(a.float(), b.float(), atol=1e-6)


def test_epoch_updates_step_once_per_pass_and_number_their_updates(two_cliques, monkeypatch):
    from ep_gpu import optim
    steps, applies = [], []
    monkeypatch.setattr(optim.SparseTableOptimizer, "step", lambda self, t, noise=0.0: steps.append(t))
    real_apply = optim.EpochGradients.apply
    monkeypatch.setattr(optim.EpochGradients, "apply",
                        lambda self, o, t, noise=0.0: (applies.append((t, o.lr)), real_apply(self, o, t, noise)))
    train(two_cliques, config(dims=8, passes=3, batch_size=4, alpha=0.5, update_frequency="epoch"), quiet)
    assert not steps and [t for t, _ in applies] == [1, 2, 3]
    # One update per pass, so the schedule runs over the passes.
    assert [lr for _, lr in applies] == pytest.approx([learning_rate("cosine", 0.5, t, 3) for t in (1, 2, 3)])


def test_batch_updates_are_numbered_from_one_and_follow_the_schedule(two_cliques, monkeypatch):
    from ep_gpu import optim
    steps = []
    real = optim.SparseTableOptimizer.step
    monkeypatch.setattr(optim.SparseTableOptimizer, "step",
                        lambda self, t, noise=0.0: (steps.append((t, self.lr, noise)), real(self, t, noise)))
    train(two_cliques, config(dims=8, passes=4, batch_size=4, alpha=0.5, noise=0.1), quiet)
    total = 4 * 5                                           # 20 nodes in batches of 4
    assert [t for t, _, _ in steps] == list(range(1, total + 1))
    assert [lr for _, lr, _ in steps] == pytest.approx([learning_rate("cosine", 0.5, t, total) for t in range(1, total + 1)])
    assert [n for _, _, n in steps] == pytest.approx([noise_scale(0.1, t, total) for t in range(1, total + 1)])


@pytest.mark.parametrize("heads", [None, 2])
def test_epoch_updates_learn_the_cliques(two_cliques, heads):
    cfg = config(passes=60, batch_size=4, alpha=0.2, loss=EPLoss.starspace(0.5, 3), attention_heads=heads,
                 optimizer=Optimizer.rowwise_adagrad(), update_frequency="epoch")
    assert separation(node_embeddings(train(two_cliques, cfg, quiet), two_cliques)) > 0.3


def test_adamw_decays_after_every_pass_by_the_schedules_multiplier(two_cliques, monkeypatch):
    from ep_gpu import optim
    seen = []
    monkeypatch.setattr(optim.SparseTableOptimizer, "end_pass", lambda self, m, **kw: seen.append(m))
    train(two_cliques, config(dims=8, passes=3, batch_size=4, alpha=0.5, optimizer=Optimizer.adamw(0.1)), quiet)
    assert seen == pytest.approx([learning_rate("cosine", 0.5, last, 15) / 0.5 for last in (5, 10, 15)])


# The schedule and the noise, as cloverleaf's LRScheduler.

def test_cosine_schedule_warms_up_then_decays():
    alpha, total = 2.0, 100
    low, warmup = alpha / 100, total // 5
    for step in range(1, total + 1):
        if step > warmup:
            ratio = min((step - warmup) / (total - warmup), 1.0)
            want = low + 0.5 * (alpha - low) * (1 + math.cos(math.pi * ratio))
        else:
            want = low + step / warmup * (alpha - low)
        assert learning_rate("cosine", alpha, step, total) == pytest.approx(want), step
    assert learning_rate("cosine", alpha, warmup, total) == pytest.approx(alpha)      # the peak
    assert learning_rate("cosine", alpha, total, total) == pytest.approx(low)
    assert learning_rate("cosine", alpha, total + 50, total) == pytest.approx(low)    # held past the end


def test_schedule_edge_cases():
    assert learning_rate("constant", 0.3, 7, 100) == 0.3
    assert learning_rate("cosine", 0.3, 1, 0) == 0.3                # nothing planned
    # Fewer than five updates: no warmup (total // 5 == 0), the cosine from the first.
    assert learning_rate("cosine", 1.0, 1, 4) == pytest.approx(0.01 + 0.5 * 0.99 * (1 + math.cos(math.pi / 4)))
    assert learning_rate("cosine", 1.0, 4, 4) == pytest.approx(0.01)


def test_noise_decays_exponentially_to_the_floor():
    assert noise_scale(0.0, 3, 10) == 0.0 and noise_scale(1e-10, 3, 10) == 0.0
    assert noise_scale(0.5, 10, 10) == pytest.approx(1e-9, rel=1e-4)
    decay = math.exp((math.log(1e-9) - math.log(0.5)) / 10)
    assert noise_scale(0.5, 3, 10) == pytest.approx(0.5 * decay ** 3)


# What a batch computes.

def fixed_negatives(monkeypatch):
    """Negatives that depend only on the anchor, so a node's loss is the same alone or in a batch."""
    monkeypatch.setattr(sampling, "random_negatives",
                        lambda graph, nodes, count, types=None, generator=None:
                        (nodes[:, None] + 3 + 5 * torch.arange(count)[None, :]) % graph.num_nodes)


@pytest.mark.parametrize("kwargs", [
    dict(loss=EPLoss.margin(1.0, 3)), dict(loss=EPLoss.starspace(0.5, 3)), dict(loss=EPLoss.rank(0.9, 3)),
    dict(loss=EPLoss.contrastive(0.9, 0.1, 3)), dict(loss=EPLoss.infonce(0.2, Negatives.sampled(3))),
    dict(loss=EPLoss.starspace(0.5, 3), attention_heads=2),
    dict(loss=EPLoss.starspace(1.0, 3), geometry="poincare", curvature=0.5),
    dict(loss=EPLoss.margin(1.0, 3), loss_weighting=LossWeighting.Log()),
])
def test_a_batchs_gradient_is_the_sum_of_its_nodes_gradients(two_cliques, monkeypatch, kwargs):
    fixed_negatives(monkeypatch)
    cfg = config(dims=8, precision="fp32", **kwargs)
    model, _, _ = build(cfg, two_cliques.num_features, torch.device("cpu"))
    if cfg.attention_heads:
        torch.nn.init.normal_(model.pool.out.weight, std=0.3)
    ctx = Context.build(two_cliques, cfg)
    nodes = torch.tensor([0, 3, 10, 14, 19])

    def gradients(batch):
        model.zero_grad()
        per_node = weigh(node_losses(model, two_cliques, batch, cfg, torch.Generator().manual_seed(0), ctx),
                         batch, cfg, ctx)
        per_node.sum().backward()
        dense = [p.grad.clone() for p in model.dense_parameters()]
        return per_node.detach(), model.features.weight.grad.to_dense().clone(), dense

    losses_together, table, dense = gradients(nodes)
    singles = [gradients(nodes[i:i + 1]) for i in range(len(nodes))]
    assert torch.allclose(losses_together, torch.cat([s[0] for s in singles]), atol=1e-6)
    assert torch.allclose(table, sum(s[1] for s in singles), atol=1e-5)
    for i, d in enumerate(dense):
        assert torch.allclose(d, sum(s[2][i] for s in singles), atol=1e-5)
    assert table.abs().sum() > 0


def test_the_reported_loss_is_the_mean_of_the_nodes_losses(two_cliques, monkeypatch):
    fixed_negatives(monkeypatch)
    cfg = config(dims=8, passes=1, batch_size=64, alpha=1e-6, lr_schedule="constant", loss=EPLoss.margin(1.0, 3))
    lines = []
    train(two_cliques, cfg, lines.append)
    model, _, _ = build(cfg, two_cliques.num_features, torch.device("cpu"))
    ctx = Context.build(two_cliques, cfg)
    per_node = node_losses(model, two_cliques, torch.arange(20), cfg, torch.Generator().manual_seed(0), ctx)
    assert f"loss {float(per_node.detach().mean()):.5f}" in lines[0]


def test_loss_weighting_divides_by_a_function_of_the_degree(two_cliques):
    nodes = torch.tensor([0, 1, 10])                      # degrees 10, 9 and 10
    per_node = torch.tensor([2.0, 3.0, 4.0])
    degree = torch.tensor([10.0, 9.0, 10.0])
    for weighting, by in [(LossWeighting.Log(), torch.log1p(degree)), (LossWeighting.Exponential(0.5), degree.sqrt())]:
        cfg = config(loss_weighting=weighting)
        ctx = Context.build(two_cliques, cfg)
        assert torch.allclose(weigh(per_node, nodes, cfg, ctx), per_node / by)
    assert weigh(per_node, nodes, config(), Context.build(two_cliques, config())) is per_node


def test_a_node_without_neighbours_has_no_loss(tmp_path):
    edges = tmp_path / "g.edges"
    edges.write_text("n\ta\tn\tb\t1\nn\tb\tn\tc\t1\n")
    g = data.load(str(edges), directed=True)              # c has no out-edges
    for loss in (EPLoss.margin(1.0, 2), EPLoss.infonce(0.2, Negatives.sampled(2)), EPLoss.starspace(0.5, 2)):
        cfg = config(dims=4, loss=loss)
        model, _, _ = build(cfg, g.num_features, torch.device("cpu"))
        per_node = node_losses(model, g, torch.arange(3), cfg, torch.Generator().manual_seed(0), Context.build(g, cfg))
        assert per_node[2].item() == 0 and torch.isfinite(per_node).all() and per_node[0] > 0


def test_validation_loss_runs_without_dropout(two_cliques):
    cfg = config(dims=8, loss=EPLoss.starspace(0.5, 3), embedding_dropout=0.5)
    model, _, _ = build(cfg, two_cliques.num_features, torch.device("cpu"))
    ctx = Context.build(two_cliques, cfg)
    nodes = torch.arange(20)
    run = lambda: node_losses(model, two_cliques, nodes, cfg, torch.Generator().manual_seed(1), ctx)
    plain_cfg = config(dims=8, loss=EPLoss.starspace(0.5, 3))
    model.eval()
    with torch.no_grad():
        a, b = run(), run()
        plain = node_losses(model, two_cliques, nodes, plain_cfg, torch.Generator().manual_seed(1), ctx)
    assert torch.equal(a, b) and torch.equal(a, plain)
    model.train()
    torch.manual_seed(0)
    assert not torch.equal(run().detach(), a)


def test_features_of_nodes_without_a_loss_dont_move(two_cliques, monkeypatch):
    """Nodes whose loss is zero give their features an all-zero gradient; momentum from earlier
    updates mustn't move those features, as it doesn't in cloverleaf, which never collects a
    gradient for them."""
    cfg = config(dims=8, passes=1, batch_size=4, alpha=0.5, lr_schedule="constant", loss=EPLoss.margin(1.0, 2))
    model = train(two_cliques, cfg, quiet)
    before = model.features.weight.detach().clone()
    monkeypatch.setattr(trainer, "node_losses", lambda model, *a, **kw: (model.features(torch.arange(4)) * 0).sum(1))
    monkeypatch.setattr(trainer, "build", lambda *a, **kw: (model, opt, None))
    from ep_gpu.optim import SparseTableOptimizer
    opt = SparseTableOptimizer(model.features.weight, Optimizer.adam(), 0.5)
    opt.m += 1.0                                           # momentum from earlier updates
    train(two_cliques, cfg, quiet)
    assert torch.equal(model.features.weight, before)


# Settings.

@pytest.mark.parametrize("bad", [
    dict(loss="starspace"), dict(optimizer="adam"), dict(loss_weighting="log"),
    dict(alpha=0.0), dict(alpha=float("nan")), dict(dense_alpha=-1.0), dict(noise=-0.1),
    dict(dims=0), dict(batch_size=0), dict(valid_pct=1.0), dict(valid_pct=-0.1),
    dict(lr_schedule="sawtooth"), dict(lr_schedule="plateau"), dict(update_frequency="step"),
    dict(table_dtype="float16"), dict(max_nodes=0), dict(max_features=-1),
    dict(embedding_dropout=1.0), dict(attention_dropout=0.3), dict(attention_dropout=-0.1, attention_heads=2),
    dict(valid_edges=1.0),
])
def test_invalid_settings_are_rejected(bad):
    with pytest.raises(ValueError):
        check(Config(**bad))


@pytest.mark.parametrize("kwargs", [dict(precision="fp8"), dict(table_device="disk"), dict(graph_device="disk"),
                                    dict(init="zeros"), dict(keep_best_probe=True, valid_negatives=0)])
def test_invalid_settings_are_rejected_when_training(two_cliques, kwargs):
    with pytest.raises(ValueError):
        train(two_cliques, Config(dims=4, passes=1, device="cpu", **kwargs), quiet)


L = PprLists(k=5, walks=50, steps=3, beta=0.5, compression=2.0, other_type_only=True)
LOSSES = [
    EPLoss.margin(1.0, 2), EPLoss.contrastive(0.9, 0.1, 3), EPLoss.starspace(0.5, 6), EPLoss.rank(0.9, 3),
    EPLoss.rankspace(0.7, 3), EPLoss.ppr(1.0, 4, 0.25),
    EPLoss.infonce(0.1, Negatives.sampled(5)), EPLoss.infonce(0.2, Negatives.pool(64), mask_neighbours=True),
    EPLoss.listnet(0.3, L, Negatives.sampled(4), passive=True), EPLoss.listnet(0.3, L, Negatives.pool(32)),
    EPLoss.listmle(0.3, PprLists(4, 20, 0.5), Negatives.sampled(4), sample=ListSample.uniform(2)),
    EPLoss.approxndcg(0.1, L, Negatives.pool(16)),
    EPLoss.lambdarank(0.4, L, Negatives.pool(2048), sample=ListSample.by_weight(3)),
]
OPTIMIZERS = [Optimizer.adam(), Optimizer.adamw(), Optimizer.adamw(0.05), Optimizer.rowwise_adam(),
              Optimizer.rowwise_adagrad()]
WEIGHTINGS = [None, LossWeighting.Log(), LossWeighting.Exponential(0.5)]


@pytest.mark.parametrize("kind,value", [("loss", v) for v in LOSSES] + [("optimizer", v) for v in OPTIMIZERS]
                         + [("loss_weighting", v) for v in WEIGHTINGS[1:]])
def test_typed_settings_round_trip_as_text_and_as_json(kind, value):
    assert spec.parse(kind, spec.text(value)) == value
    assert spec.from_json(kind, json.loads(json.dumps(spec.to_json(value)))) == value
    assert isinstance(spec.to_json(value), dict) and "type" in spec.to_json(value)


def test_text_forms():
    assert spec.parse("loss", "starspace(gamma=1.0, negatives=6)") == EPLoss.starspace(1.0, 6)
    assert spec.parse("loss", "EPLoss.margin(1)") == EPLoss.margin(1.0, 1)
    assert spec.parse("loss", "infonce(0.1, Negatives.sampled(5), mask_neighbours=True)") == \
        EPLoss.infonce(0.1, Negatives.sampled(5), True)
    assert spec.parse("loss", "lambdarank(temperature=0.4, lists=PprLists(k=100, walks=2000, steps=3, beta=0.5), "
                              "negatives=pool(2048), sample=by_weight(10))") == \
        EPLoss.lambdarank(0.4, PprLists(100, 2000, 3, beta=0.5), Negatives.pool(2048), ListSample.by_weight(10))
    assert spec.parse("optimizer", "adam") == Optimizer.adam() == spec.parse("optimizer", "Optimizer.adam()")
    assert spec.parse("optimizer", "adamw(0.01)") == Optimizer.adamw(0.01)
    assert spec.parse("loss_weighting", "Exponential(0.5)") == LossWeighting.Exponential(0.5)
    assert spec.text(EPLoss.starspace(1, 6)) == "starspace(gamma=1.0, negatives=6)"


@pytest.mark.parametrize("kind,text", [
    ("loss", "nope(1)"), ("loss", "__import__('os')"), ("loss", "starspace(gamma=[1], negatives=2)"), ("loss", "3"),
    ("loss", "starspace"), ("loss", "starspace(1.0, 2"), ("loss", "adam()"), ("optimizer", "starspace(1.0, 2)"),
    ("loss", "os.system('true')"), ("loss", "infonce(0.1, 5)"), ("loss", "infonce(0.0, sampled(5))"),
    ("optimizer", "adamw(-1)"), ("loss_weighting", "Log"), ("loss", "margin(gamma=1.0, negatives=2, extra=3)"),
])
def test_text_that_isnt_a_setting_is_rejected(kind, text):
    if kind == "loss_weighting" and text == "Log":         # a bare name constructs: Log() takes nothing
        assert spec.parse(kind, text) == LossWeighting.Log()
        return
    with pytest.raises((ValueError, TypeError)):
        spec.parse(kind, text)


def test_constructors_clamp_negatives_as_cloverleafs():
    assert EPLoss.margin(1.0, 0).negatives == 1 and EPLoss.starspace(0.5, 0).negatives == 1
    assert EPLoss.rankspace(0.5, 3).negatives == 3 and EPLoss.ppr(1.0, 0, 0.5).negatives == 1
    assert EPLoss.margin(2.0) == EPLoss.margin(2.0, 1)


@pytest.mark.parametrize("loss", LOSSES)
@pytest.mark.parametrize("extra", [
    dict(),
    dict(optimizer=Optimizer.adamw(0.05), loss_weighting=LossWeighting.Exponential(0.5), max_nodes=12,
         max_features=0.4, negative_types="query=product;product=query", attention_heads=4,
         attention_dropout=0.2, embedding_dropout=0.1, geometry="euclidean", noise=0.01, update_frequency="epoch",
         lr_schedule="constant", init="glorot", table_dtype="bfloat16", precision="tf32", valid_edges=0.1),
])
def test_settings_round_trip_through_json(loss, extra):
    cfg = Config(loss=loss, device="cpu", **extra)
    shared, own = settings(cfg)
    shared, own = json.loads(json.dumps(shared)), json.loads(json.dumps(own))
    back = from_settings(shared, own)
    assert back == cfg
    assert settings(back) == (shared, own)
    assert isinstance(shared["loss"], dict) and isinstance(shared["optimizer"], dict)
    assert set(own) == set(trainer.GPU_ONLY) and not set(shared) & set(own)


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
@pytest.mark.parametrize("weighting", WEIGHTINGS)
def test_optimizer_and_weighting_settings_round_trip(optimizer, weighting):
    cfg = Config(optimizer=optimizer, loss_weighting=weighting)
    shared, own = (json.loads(json.dumps(part)) for part in settings(cfg))
    assert from_settings(shared, own) == cfg and settings(from_settings(shared, own)) == (shared, own)
    assert (shared["loss_weighting"] is None) == (weighting is None)


def test_settings_fill_in_the_defaults_that_apply():
    shared, _ = settings(Config(loss=EPLoss.starspace(0.5, 2), nearest_negatives=3, geometry="poincare"))
    assert shared["negative_pool"] == 2048 and shared["curvature"] == 1.0
    assert shared["random_negatives_from_pool"] is True
    shared, _ = settings(Config())
    assert shared["negative_pool"] is None and shared["curvature"] is None
    assert shared["random_negatives_from_pool"] is None
    # They read back as a configuration that trains the same way, and settles: a second round
    # trip changes nothing.
    cfg = from_settings(*settings(Config(loss=EPLoss.starspace(0.5, 2), nearest_negatives=3, geometry="poincare")))
    check(cfg)
    assert (cfg.negative_pool, cfg.random_negatives_from_pool, cfg.curvature) == (2048, True, 1.0) and from_settings(*settings(cfg)) == cfg


def test_settings_tag_typed_values_with_their_type():
    shared, _ = settings(Config(loss=EPLoss.starspace(1.0, 2), optimizer=Optimizer.adamw(0.01),
                                loss_weighting=LossWeighting.Exponential(0.5)))
    assert shared["loss"] == {"type": "starspace", "gamma": 1.0, "negatives": 2}
    assert shared["optimizer"]["type"] == "adamw" and shared["optimizer"]["weight_decay"] == 0.01
    assert shared["loss_weighting"]["weight"] == 0.5
    listwise = spec.to_json(EPLoss.lambdarank(0.4, PprLists(5, 50, 3), Negatives.pool(16), ListSample.by_weight(3)))
    assert listwise["type"] == "lambdarank" and listwise["temperature"] == 0.4
    assert listwise["lists"]["k"] == 5 and listwise["negatives"]["size"] == 16 and listwise["sample"]["m"] == 3
    assert spec.to_json(EPLoss.listnet(0.4, PprLists(5, 50, 3), Negatives.sampled(2), passive=True))["passive"] is True


def test_missing_settings_take_their_defaults():
    assert from_settings({}) == Config()
    assert from_settings({"dims": 7}, {"table_dtype": "bfloat16"}) == Config(dims=7, table_dtype="bfloat16")
    assert from_settings({"loss": {"type": "starspace", "gamma": 0.5, "negatives": 2}}) == \
        Config(loss=EPLoss.starspace(0.5, 2))


@pytest.mark.parametrize("shared,own", [
    ({"lr": 0.1}, None), ({"gamma": 1.0}, None), ({}, {"checkpoint": True}), ({"dims": 8, "pooling": "mean"}, None),
])
def test_unknown_settings_are_rejected(shared, own):
    with pytest.raises(ValueError, match="unknown settings"):
        from_settings(shared, own)


@pytest.mark.parametrize("kind,value", [
    ("loss", {"type": "margin_sq", "gamma": 1.0, "negatives": 2}), ("loss", {"gamma": 1.0}), ("loss", "starspace"),
    ("loss", {"type": "adam"}), ("optimizer", {"type": "sgd"}), ("optimizer", {"type": "starspace"}),
    ("loss_weighting", {"type": "Linear"}),
    ("loss", {"type": "starspace", "gamma": 1.0, "negatives": 2, "extra": 1}),
    ("loss", {"type": "infonce", "temperature": 0.1, "negatives": {"type": "everything"}, "mask_neighbours": False}),
    ("loss", {"type": "listnet", "temperature": 0.1, "lists": "lists", "negatives": {"type": "sampled", "n": 2},
              "sample": None, "passive": False}),
    ("loss", {"type": "listnet", "temperature": 0.1, "lists": {"k": 5, "walks": 10, "steps": 0.5},
              "negatives": {"type": "sampled", "n": 2}, "sample": {"type": "top", "m": 2}, "passive": False}),
])
def test_unknown_type_tags_and_malformed_typed_settings_are_rejected(kind, value):
    with pytest.raises(ValueError):
        spec.from_json(kind, value)
    if kind == "loss":
        with pytest.raises(ValueError):
            from_settings({"loss": value})


# The command line.

def run_cli(tmp_path, *args):
    edges = tmp_path / "g.edges"
    edges.write_text("".join(f"query\tq{i}\tproduct\tp{(i + j) % 5}\t1\n" for i in range(8) for j in range(2)))
    feats = tmp_path / "g.features"
    feats.write_text("".join(f"query\tq{i}\tw{i % 3} w{i % 4}\n" for i in range(8))
                     + "".join(f"product\tp{i}\tw{i % 3} t{i}\n" for i in range(5)))
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    return subprocess.run([sys.executable, "-m", "ep_gpu.train", "--edges", str(edges), "--features", str(feats),
                           "--device", "cpu", "--dims", "8", "--passes", "2", "--batch-size", "4", *args],
                          cwd=root, capture_output=True, text=True, timeout=120)


def test_command_line_takes_typed_settings_as_text(tmp_path):
    prefix = str(tmp_path / "m")
    done = run_cli(tmp_path, "--out", prefix, "--loss", "starspace(gamma=0.5, negatives=3)",
                   "--optimizer", "rowwise_adagrad()", "--loss-weighting", "Log()", "--alpha", "0.1",
                   "--nearest-negatives", "2", "--negative-pool", "8", "--negative-types", "query=product;product=query",
                   "--max-nodes", "2", "--max-features", "0.5", "--geometry", "poincare", "--curvature", "0.5",
                   "--weighted-neighbor-averaging")
    assert done.returncode == 0, done.stderr
    assert "pass 2/2" in done.stdout
    for suffix in (".settings.json", ".aggregator", ".feature-embeddings", ".node-embeddings"):
        assert os.path.exists(prefix + suffix), suffix
    cfg = load_settings(prefix + ".settings.json")
    assert cfg.loss == EPLoss.starspace(0.5, 3) and cfg.optimizer == Optimizer.rowwise_adagrad()
    assert cfg.loss_weighting == LossWeighting.Log() and cfg.alpha == 0.1 and cfg.dims == 8
    assert (cfg.nearest_negatives, cfg.negative_pool, cfg.max_nodes, cfg.max_features) == (2, 8, 2, 0.5)
    assert (cfg.geometry, cfg.curvature, cfg.weighted_neighbor_averaging) == ("poincare", 0.5, True)


def test_command_line_trains_a_listwise_loss(tmp_path):
    done = run_cli(tmp_path, "--no-export", "--loss",
                   "lambdarank(temperature=0.3, lists=PprLists(k=3, walks=50, steps=3), negatives=pool(8), "
                   "sample=by_weight(2))")
    assert done.returncode == 0, done.stderr
    assert "ppr lists in" in done.stdout and "pass 2/2" in done.stdout


@pytest.mark.parametrize("args", [
    ["--loss", "starspace"], ["--loss", "margin_sq(1.0, 2)"], ["--optimizer", "sgd()"],
    ["--loss", "rank(0.5, 2)", "--geometry", "poincare"], ["--negative-pool", "8"], ["--lr", "0.1"],
])
def test_command_line_rejects_bad_settings(tmp_path, args):
    done = run_cli(tmp_path, "--no-export", *args)
    assert done.returncode == 2 and "error" in done.stderr
