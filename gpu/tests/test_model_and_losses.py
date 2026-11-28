import math

import pytest
import torch

from ep_gpu import losses
from ep_gpu.model import AttentionPool, EPModel, MeanPool, weighted_mean


def test_mean_pool_ignores_padding_and_empty_rows_are_zero():
    x = torch.tensor([[[1., 0.], [3., 2.], [100., 100.]],
                      [[5., 5.], [7., 7.], [9., 9.]]])
    w = torch.tensor([[1., 1., 0.], [0., 0., 0.]])
    out = MeanPool()(x, w)
    assert torch.allclose(out[0], torch.tensor([2., 1.]))
    assert torch.allclose(out[1], torch.zeros(2))


def test_weighted_mean_uses_weights():
    x = torch.tensor([[[0.], [4.]]])
    assert torch.allclose(weighted_mean(x, torch.tensor([[3., 1.]])), torch.tensor([[1.]]))


def test_attention_starts_as_mean_pooling():
    torch.manual_seed(0)
    pool = AttentionPool(8, 2)
    x = torch.randn(3, 5, 8)
    w = torch.tensor([[1., 1., 1., 0., 0.], [1., 0., 0., 0., 0.], [2., 1., 1., 1., 1.]])
    assert torch.allclose(pool(x, w), weighted_mean(x, w), atol=1e-6)


def trained_pool():
    torch.manual_seed(0)
    pool = AttentionPool(8, 2)
    torch.nn.init.normal_(pool.out.weight)
    return pool


def test_attention_ignores_padded_tokens():
    pool = trained_pool()
    x = torch.randn(2, 5, 8)
    w = torch.tensor([[1., 1., 1., 0., 0.], [1., 1., 0., 0., 0.]])
    changed = x.clone()
    changed[:, 3:] = torch.randn(2, 2, 8) * 100
    assert torch.allclose(pool(x, w), pool(changed, w), atol=1e-5)


def test_attention_is_permutation_invariant():
    pool = trained_pool()
    x = torch.randn(1, 4, 8)
    w = torch.ones(1, 4)
    perm = torch.tensor([2, 0, 3, 1])
    assert torch.allclose(pool(x, w), pool(x[:, perm], w[:, perm]), atol=1e-5)


def test_attention_row_without_tokens_is_zero_and_finite():
    pool = trained_pool()
    out = pool(torch.randn(1, 3, 8), torch.zeros(1, 3))
    assert torch.isfinite(out).all() and torch.allclose(out, torch.zeros(1, 8))


@pytest.mark.parametrize("init", ["unit", "glorot"])
def test_init(init):
    m = EPModel(50, 16, init=init, seed=1)
    w = m.features.weight
    if init == "unit":
        assert torch.allclose(w.norm(dim=1), torch.ones(50), atol=1e-5)
    else:
        assert w.abs().max() <= math.sqrt(6 / 66) + 1e-6


def test_margin_averages_only_positive_terms():
    t = torch.tensor([[0., 0.]])
    h = torch.tensor([[1., 0.]])                      # |t - h| = 1
    hu = torch.tensor([[[3., 0.], [0., 1.5]]])        # distances 3 and 1.5
    # gamma 1: terms max(0, 2 - 3) = 0 and max(0, 2 - 1.5) = 0.5 -> mean of positive = 0.5
    assert torch.allclose(losses.margin(t, h, hu, 1.0), torch.tensor([0.5]))
    # gamma 0.1: both terms zero -> 0
    assert torch.allclose(losses.margin(t, h, hu, 0.1), torch.tensor([0.0]))


def test_starspace_compares_negatives_with_h():
    t = torch.tensor([[1., 0.]])
    h = torch.tensor([[1., 1.]])                      # cos(t, h) = 0.7071
    hu = torch.tensor([[[0., 2.], [-1., -1.]]])       # cos(h, hu) = 0.7071 and -1
    out = losses.starspace(t, h, hu, 0.5)
    # terms: max(0, 0.5 - 0) = 0.5 and max(0, 0.5 - 1.7071) = 0 -> 0.5
    assert torch.allclose(out, torch.tensor([0.5]), atol=1e-5)


def test_rank_loss_is_negative_log_probability_below_tau():
    t = torch.tensor([[1., 0.]])
    h = torch.tensor([[1., 0.]])
    hu = torch.tensor([[[0., 0.]]])
    # logits [0, 1] -> p(positive) = e / (1 + e) = 0.731
    p = math.e / (1 + math.e)
    assert torch.allclose(losses.rank(t, h, hu, 0.9), torch.tensor([-math.log(p)]), atol=1e-5)
    assert torch.allclose(losses.rank(t, h, hu, 0.5), torch.tensor([0.0]))


def test_rankspace_is_the_sum():
    torch.manual_seed(0)
    t, h, hu = torch.randn(4, 3), torch.randn(4, 3), torch.randn(4, 2, 3)
    assert torch.allclose(losses.rankspace(t, h, hu, 0.4),
                          losses.starspace(t, h, hu, 0.4) + losses.rank(t, h, hu, 0.4))


@pytest.mark.parametrize("pooling", ["mean", "attention"])
def test_deduplicated_embedding_matches_the_padded_reference(pooling):
    torch.manual_seed(0)
    m = EPModel(30, 8, pooling=pooling, heads=2, seed=0)
    if pooling == "attention":
        torch.nn.init.normal_(m.pool.out.weight)
    # Repeated features within and across rows and groups, padding, and a row with no tokens.
    a = (torch.tensor([[1, 2, 2, 0], [3, 4, 0, 0]]), torch.tensor([[1., 1., 2., 0.], [1., 1., 0., 0.]]))
    b = (torch.tensor([[2, 5, 1], [0, 0, 0]]), torch.tensor([[0.5, 1., 1.], [0., 0., 0.]]))
    got = m.embed_groups([a, b])
    for (f, w), out in zip([a, b], got):
        assert torch.allclose(out, m.pool(m.features(f), w), atol=1e-5)


def test_deduplicated_embedding_gives_the_same_gradients():
    torch.manual_seed(0)
    f = torch.tensor([[1, 2, 2], [2, 3, 0]])
    w = torch.tensor([[1., 1., 1.], [1., 2., 0.]])
    grads = []
    for dedup in (True, False):
        m = EPModel(5, 4, seed=1)
        out = m.embed(f, w) if dedup else m.pool(m.features(f), w)
        (out ** 2).sum().backward()
        grads.append(m.features.weight.grad.to_dense())
    assert torch.allclose(grads[0], grads[1], atol=1e-6)


@pytest.mark.parametrize("dims,heads", [(151, 1), (151, 4), (8, 3), (3, 4)])
def test_attention_handles_any_dims_and_heads(dims, heads):
    pool = AttentionPool(dims, heads)
    assert pool.head_dims % 8 == 0
    torch.nn.init.normal_(pool.out.weight)
    x, w = torch.randn(2, 5, dims), torch.ones(2, 5)
    out = pool(x, w)
    assert out.shape == (2, dims) and torch.isfinite(out).all()


def test_infonce_is_cross_entropy_over_scaled_cosines():
    t = torch.tensor([[1., 0.]])
    h = torch.tensor([[2., 0.]])
    hu = torch.tensor([[[0., 3.], [-1., 0.]]])
    logits = torch.tensor([1.0, 0.0, -1.0]) / 0.5
    expected = -torch.log_softmax(logits, dim=0)[0]
    assert torch.allclose(losses.infonce(t, h, hu, 0.5), expected[None], atol=1e-6)


def test_infonce_pool_matches_gathering_every_pool_node():
    torch.manual_seed(0)
    t, h, pool = torch.randn(3, 4), torch.randn(3, 4), torch.randn(5, 4)
    nodes, pool_nodes = torch.tensor([7, 2, 9]), torch.tensor([1, 2, 3, 4, 5])
    exclude = pool_nodes[None, :] == nodes[:, None]
    got = losses.infonce_pool(t, h, pool, exclude, 0.1)
    for i in range(3):
        keep = ~exclude[i]
        ref = losses.infonce(t[i:i + 1], h[i:i + 1], pool[keep][None], 0.1)
        assert torch.allclose(got[i], ref[0], atol=1e-5)


def _listwise_case():
    torch.manual_seed(0)
    pos_logits = torch.randn(3, 4, dtype=torch.float64)
    neg_logits = torch.randn(3, 5, dtype=torch.float64)
    pos_w = torch.tensor([[0.5, 0.3, 0.2, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
                         dtype=torch.float64)
    return pos_logits, pos_w, neg_logits


def test_listnet_is_cross_entropy_against_the_list_weights():
    pos_logits, pos_w, neg_logits = _listwise_case()
    got = losses.listnet(pos_logits, pos_w, neg_logits)
    for b in range(3):
        k = int((pos_w[b] > 0).sum())
        log_p = torch.log_softmax(torch.cat([pos_logits[b, :k], neg_logits[b]]), 0)
        assert torch.allclose(got[b], -(pos_w[b, :k] * log_p[:k]).sum())


def test_passive_listnet_skips_positives_already_as_likely_as_their_weight():
    pos_logits = torch.tensor([[5.0, -5.0]])
    pos_w = torch.tensor([[0.5, 0.5]])
    neg_logits = torch.tensor([[-5.0]])
    log_p = torch.log_softmax(torch.tensor([5.0, -5.0, -5.0]), 0)
    assert torch.allclose(losses.listnet(pos_logits, pos_w, neg_logits, passive=True), -0.5 * log_p[1])
    assert torch.allclose(losses.listnet(pos_logits, pos_w, neg_logits), -0.5 * log_p[:2].sum())


def test_listmle_scores_only_the_positives_positions():
    pos_logits, pos_w, neg_logits = _listwise_case()
    got = losses.listmle(pos_logits, pos_w, neg_logits)
    for b in range(3):
        k = int((pos_w[b] > 0).sum())
        logits = torch.cat([pos_logits[b, :k], neg_logits[b]])
        want = sum(torch.logsumexp(logits[i:], 0) - logits[i] for i in range(k))
        assert torch.allclose(got[b], torch.as_tensor(want, dtype=got.dtype))
    shuffled = losses.listmle(pos_logits, pos_w, neg_logits.flip(1))
    assert torch.allclose(got, shuffled)


def test_masked_negatives_drop_out_and_keep_gradients_finite():
    pos_logits, pos_w, neg_logits = _listwise_case()
    pos_logits.requires_grad_(True)
    masked = torch.cat([neg_logits, torch.full((3, 2), losses.MASKED, dtype=torch.float64)], 1)
    for loss in (losses.listnet, losses.listmle, losses.approxndcg, losses.lambdarank):
        assert torch.allclose(loss(pos_logits, pos_w, masked), loss(pos_logits, pos_w, neg_logits))
        loss(pos_logits, pos_w, masked).sum().backward()
        assert torch.isfinite(pos_logits.grad).all()
        pos_logits.grad = None


def _exact_ndcg(scores, gains):
    g = 2 ** gains - 1
    order = torch.argsort(scores, descending=True)
    dcg = (g[order] / torch.log2(torch.arange(len(g), dtype=g.dtype) + 2)).sum()
    ideal = (g.sort(descending=True).values / torch.log2(torch.arange(len(g), dtype=g.dtype) + 2)).sum()
    return dcg / ideal


def test_approxndcg_matches_exact_ndcg_at_low_temperature():
    """With well-separated logits (a low temperature), 1 - the exact NDCG of the order."""
    pos_w = torch.tensor([[0.5, 0.3, 0.2]], dtype=torch.float64)
    for order in ([3.0, 2.0, 1.0, 0.0, -1.0], [-1.0, 0.0, 3.0, 2.0, 1.0], [1.0, 3.0, -1.0, 2.0, 0.0]):
        logits = torch.tensor(order, dtype=torch.float64) * 100
        got = losses.approxndcg(logits[None, :3], pos_w, logits[None, 3:])
        want = 1 - _exact_ndcg(logits, torch.cat([pos_w[0], torch.zeros(2, dtype=torch.float64)]))
        assert torch.allclose(got[0], want, atol=1e-6), order
    # Empty lists score 0.
    assert losses.approxndcg(torch.zeros(1, 2), torch.zeros(1, 2), torch.zeros(1, 3)).item() == 0


def test_approxndcg_matches_cloverleafs():
    """The same quantity as cloverleaf's PprRank approxndcg (checked there against exact NDCG)."""
    pos_logits, pos_w, neg_logits = _listwise_case()
    got = losses.approxndcg(pos_logits, pos_w, neg_logits)
    for b in range(2):
        k = int((pos_w[b] > 0).sum())
        logits = torch.cat([pos_logits[b, :k], neg_logits[b]])
        gains = 2 ** pos_w[b, :k] - 1
        rank = torch.stack([0.5 + torch.sigmoid(logits - logits[i]).sum() for i in range(k)])
        ideal = (gains.sort(descending=True).values / torch.log2(torch.arange(k, dtype=gains.dtype) + 2)).sum()
        want = 1 - (gains / torch.log2(1 + rank)).sum() / ideal
        assert torch.allclose(got[b], want)


def test_embedding_dropout_only_in_training():
    from ep_gpu.model import EPModel
    model = EPModel(20, 8, seed=1, embedding_dropout=0.5)
    ids = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]])
    w = torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
    plain = EPModel(20, 8, seed=1)
    model.eval()
    assert torch.allclose(model.embed(ids, w), plain.embed(ids, w))
    model.train()
    torch.manual_seed(0)
    a, b = model.embed(ids, w), model.embed(ids, w)
    assert not torch.allclose(a, b), "each call draws new masks"
    # Inverted dropout keeps the mean on average.
    torch.manual_seed(0)
    avg = torch.stack([model.embed(ids, w) for _ in range(4000)]).mean(0)
    assert torch.allclose(avg, plain.embed(ids, w), atol=0.03)
    for bad in (-0.1, 1.0):
        with pytest.raises(ValueError):
            EPModel(20, 8, embedding_dropout=bad)


@pytest.mark.parametrize("loss", ["starspace", "listnet"])
def test_embedding_dropout_trains(tmp_path, loss):
    from ep_gpu import data
    from ep_gpu.train import Config, node_embeddings, train, build_lists
    path = tmp_path / "g.edges"
    with open(path, "w") as f:
        for base in (0, 10):
            for i in range(base, base + 10):
                for j in range(i + 1, base + 10):
                    f.write(f"n\t{i}\tn\t{j}\t1\n")
    graph = data.load(str(path))
    cfg = Config(dims=8, passes=30, batch_size=4, lr=0.1, negatives=3, negative_pool=16, loss=loss,
                 gamma=0.1 if loss == "listnet" else 0.5, ppr_k=5, ppr_walks=200, embedding_dropout=0.3,
                 device="cpu", seed=3)
    lists = build_lists(str(path), graph, cfg, log=lambda m: None) if loss == "listnet" else None
    model = train(graph, cfg, log=lambda m: None, lists=lists)
    X = torch.nn.functional.normalize(node_embeddings(model, graph), dim=1)
    S = X @ X.T
    same = torch.tensor([[(i < 10) == (j < 10) for j in range(20)] for i in range(20)])
    off = ~torch.eye(20, dtype=torch.bool)
    assert S[same & off].mean() > S[~same].mean() + 0.2


def test_lambdarank_is_the_delta_ndcg_weighted_pairwise_logistic_loss():
    pos_logits, pos_w, neg_logits = _listwise_case()
    pos_logits.requires_grad_(True)
    got = losses.lambdarank(pos_logits, pos_w, neg_logits)
    for b in range(3):
        k = int((pos_w[b] > 0).sum())
        logits = torch.cat([pos_logits[b, :k], neg_logits[b]]).detach()
        gains = torch.cat([2 ** pos_w[b, :k] - 1, torch.zeros(5, dtype=torch.float64)])
        rank = torch.empty_like(logits)
        rank[logits.argsort(descending=True)] = torch.arange(1, len(logits) + 1, dtype=torch.float64)
        ideal = (gains.sort(descending=True).values / torch.log2(torch.arange(len(gains), dtype=gains.dtype) + 2)).sum()
        want = torch.zeros((), dtype=torch.float64)
        for i in range(k):
            for j in range(len(logits)):
                if gains[i] > gains[j]:
                    swap = (gains[i] - gains[j]) * (1 / torch.log2(1 + rank[i]) - 1 / torch.log2(1 + rank[j])).abs()
                    want = want + swap / ideal * torch.log1p(torch.exp(logits[j] - logits[i]))
        assert torch.allclose(got[b], want), b
    assert got[2].item() == 0                                   # an empty list
    # The ranks carry no gradient: each positive's gradient is the sum of its pairs' lambdas.
    got.sum().backward()
    assert torch.isfinite(pos_logits.grad).all() and (pos_logits.grad[2] == 0).all()
    assert (pos_logits.grad[1, 0] < 0) and (pos_logits.grad[1, 1:] == 0).all()


def test_lambdarank_is_lower_for_a_better_order():
    pos_w = torch.tensor([[0.6, 0.4]], dtype=torch.float64)
    loss = lambda pos, neg: losses.lambdarank(torch.tensor([pos], dtype=torch.float64), pos_w,
                                              torch.tensor([neg], dtype=torch.float64)).item()
    right, swapped, buried = loss([3.0, 2.0], [0.0, -1.0]), loss([2.0, 3.0], [0.0, -1.0]), loss([0.0, -1.0], [3.0, 2.0])
    assert 0 < right < swapped < buried
