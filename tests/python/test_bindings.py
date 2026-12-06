"""Tests of the Python bindings: argument handling, enums, indexing and the
input checks that turn bad inputs into Python exceptions instead of panics.

Build the module first (`maturin develop --release`), then run `pytest`.
"""
import gzip
import math

import pytest

import cloverleaf as cl


def n(i):
    return ("n", str(i))


@pytest.fixture
def graph():
    gb = cl.GraphBuilder()
    for a, b in [(0, 1), (1, 2), (2, 0), (2, 3)]:
        gb.add_edge(n(a), n(b), 1.0, cl.EdgeType.Undirected)
    return gb.build_graph()


def embeddings(order, distance=cl.Distance.Cosine):
    return cl.NodeEmbeddings.new_from_list(
        [(n(i), [float(i), 1.0]) for i in order], distance
    )


# Optional arguments and argument conversion


def test_optional_args_default_to_none(graph):
    graph.get_edges(n(0))
    cl.RandomWalker(0.5, 50).walk(graph, n(0))


@pytest.mark.parametrize("filter_type", ["n", ["n"]])
def test_filter_type_accepts_str_and_list(graph, filter_type):
    cl.RandomWalker(0.5, 50).walk(graph, n(0), seed=1, k=3, filter_type=filter_type)


def test_simple_enums_compare():
    assert cl.Distance.Cosine == cl.Distance.Cosine
    assert cl.EdgeType.Directed != cl.EdgeType.Undirected


# NodeEmbeddings


def test_new_from_list_rejects_ragged_embeddings():
    with pytest.raises(ValueError):
        cl.NodeEmbeddings.new_from_list(
            [(n(0), [1.0, 2.0]), (n(1), [1.0])], cl.Distance.Cosine
        )


def test_node_embeddings_indexing():
    ne = embeddings(range(4), cl.Distance.Euclidean)
    assert ne[-1] == (n(3), [3.0, 1.0])
    with pytest.raises(IndexError):
        ne[-5]
    with pytest.raises(IndexError):
        ne[4]


def test_set_embedding_checks_dimensions():
    ne = embeddings(range(4))
    with pytest.raises(ValueError):
        ne.set_embedding(n(0), [1.0, 2.0, 3.0])
    ne.set_embedding(n(0), [9.0, 9.0])
    assert ne.get_embedding(n(0)) == [9.0, 9.0]


def test_vocab_iteration_and_nearest_neighbor():
    ne = embeddings(range(4), cl.Distance.Euclidean)
    assert list(ne.vocab()) == [n(i) for i in range(4)]
    assert len(ne.nearest_neighbor([3.0, 1.0], 2)) == 2


def test_builder_rejects_wrong_dimensions_without_touching_vocab():
    b = cl.NodeEmbeddingsBuilder(cl.Distance.Cosine)
    b.add_embedding(n(0), [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        b.add_embedding(n(1), [1.0, 2.0, 3.0, 4.0, 5.0])
    b.add_embedding(n(1), [4.0, 5.0, 6.0])
    ne = b.build()
    assert ne.dims() == 3
    assert ne[1] == (n(1), [4.0, 5.0, 6.0])
    assert len(list(ne.vocab())) == 2


# FeatureSet


def test_empty_prefix_delimiter_is_rejected():
    with pytest.raises(ValueError):
        cl.FeatureNamespace.prefix("")


@pytest.fixture
def gz_features(tmp_path):
    path = tmp_path / "feats.gz"
    with gzip.open(path, "wt") as f:
        for i in range(4):
            f.write(f"n\t{i}\tcolor::red size→big\n")
    return str(path)


@pytest.mark.parametrize(
    "delim, expected", [("::", ("color", "red")), ("→", ("size", "big"))]
)
def test_gz_features_with_prefix_delimiters(gz_features, delim, expected):
    fs = cl.FeatureSet.new_from_file(gz_features, cl.FeatureNamespace.prefix(delim))
    assert expected in fs.get_features(n(0))


def test_feature_set_index_out_of_range(gz_features):
    fs = cl.FeatureSet.new_from_file(gz_features)
    with pytest.raises(IndexError):
        fs[-1000]


# Vocab alignment between graphs, features and embeddings


def test_propagate_rejects_misaligned_features(graph, tmp_path):
    # The feature file lists the nodes in a different order than the graph.
    path = tmp_path / "feats_reordered"
    path.write_text("".join(f"n\t{i}\tf{i}\n" for i in [3, 2, 1, 0]))
    fs = cl.FeatureSet.new_from_file(str(path))
    with pytest.raises(ValueError):
        cl.FeaturePropagator(2).propagate(graph, fs)


def test_propagate_accepts_aligned_features(graph):
    cl.FeaturePropagator(2).propagate(graph, cl.FeatureSet.new_from_graph(graph))


def test_align_rejects_misaligned_embeddings(graph):
    with pytest.raises(ValueError):
        cl.NeighborhoodAligner().align(embeddings([3, 2, 1, 0]), graph)


def test_align_accepts_aligned_embeddings(graph):
    out = cl.NeighborhoodAligner(alpha=0.5).align(embeddings(range(4)), graph)
    assert out.dims() == 2


def test_neighborhood_samplers(graph, tmp_path):
    # A path 0 - 1 - 2 - 3 - 4; node i's embedding is [i, 0].
    path = tmp_path / "path.edges"
    path.write_text("".join(f"n\t{i}\tn\t{i + 1}\t1\n" for i in range(4)))
    g = cl.Graph.load(str(path), cl.EdgeType.Undirected)
    embs = cl.NodeEmbeddings(g, 2, cl.Distance.Euclidean)
    for node in g.vocab():
        embs.set_embedding(node, [float(node[1]), 0.0])
    x = lambda out, i: out.get_embedding(("n", str(i)))[0]
    direct = cl.NeighborhoodAligner(alpha=0.0).align(embs, g)
    assert x(direct, 2) == pytest.approx(2.0) and x(direct, 0) == pytest.approx(1.0)
    same = cl.NeighborhoodAligner(alpha=0.0, sampler=cl.NeighborhoodSampler.edges()).align(embs, g)
    assert [x(same, i) for i in range(5)] == pytest.approx([x(direct, i) for i in range(5)])
    # Two-step walks from 0 end on 0 (left out) or 2; from 2, on 0 or 4 (and 2).  Enough walks that
    # the 0.1 tolerance below is seven standard deviations, whatever the seed.
    two = cl.NeighborhoodAligner(alpha=0.0, sampler=cl.NeighborhoodSampler.ppr(2, walks=40000, seed=3)).align(embs, g)
    assert x(two, 0) == pytest.approx(2.0) and x(two, 2) == pytest.approx(2.0, abs=0.1)
    assert "ppr" in repr(cl.NeighborhoodSampler.ppr(0.5, k=10)) and "Sampler" in repr(cl.NeighborhoodAligner())
    for bad in [dict(steps=0.0), dict(steps=2.5), dict(steps=2, k=0), dict(steps=2, walks=0), dict(steps=2, beta=-1.0)]:
        with pytest.raises(ValueError):
            cl.NeighborhoodSampler.ppr(**bad)
    with pytest.raises(ValueError):
        cl.NeighborhoodAligner(max_neighbors=3, sampler=cl.NeighborhoodSampler.edges())


def test_graph_ann_rejects_misaligned_embeddings(graph):
    ann = cl.GraphAnn(graph, max_steps=20)
    with pytest.raises(ValueError):
        ann.find(cl.Query.embedding([1.0, 1.0]), embeddings([3, 2, 1, 0]), 2, seed=1)


def test_graph_ann_accepts_aligned_embeddings(graph):
    found = cl.GraphAnn(graph, max_steps=20).find(cl.Query.node(*n(1)), embeddings(range(4)), 2, seed=1)
    assert len(found) == 2 and all(node in [n(i) for i in range(4)] for node, _ in found)


def test_ppr_embedder_rejects_misaligned_features(graph, tmp_path):
    path = tmp_path / "feats_reordered"
    path.write_text("".join(f"n\t{i}\tf{i}\n" for i in [3, 2, 1, 0]))
    fs = cl.FeatureSet.new_from_file(str(path))
    with pytest.raises(ValueError):
        cl.PPREmbedder(8, 10, 0.5).learn(graph, fs)


def test_ppr_embedder_learns_aligned_features(graph):
    fs = cl.FeatureSet.new_from_graph(graph)
    out = cl.PPREmbedder(8, 10, 0.5).learn(graph, fs, seed=1)
    assert (out.len(), out.dims()) == (4, 8)
    # Featureless nodes were given a feature of their own.
    assert fs.num_features() == 4


def test_embedding_aligner_node_query_uses_original_embedding():
    # A node query is a point in the original space, where its anchors are searched for: it must
    # map exactly like the raw embedding the node has there, not its translated one.
    orig = cl.NodeEmbeddings.new_from_list(
        [(n(i), e) for i, e in enumerate([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])],
        cl.Distance.Euclidean)
    translated = cl.NodeEmbeddings.new_from_list(
        [(n(i), e) for i, e in enumerate([[0., 0.], [3., 0.], [0., 3.], [3., 3.]])],
        cl.Distance.Euclidean)
    ann = cl.EmbAnn(orig, 2, 2, seed=1)
    aligner = cl.EmbeddingAligner(3, 0, 0.1, 0.0, 20)
    by_node = aligner.align(orig, ann, translated, cl.Query.node(*n(1)), seed=1)
    by_embedding = aligner.align(orig, ann, translated, cl.Query.embedding([1., 0.]), seed=1)
    assert by_node == by_embedding


def test_embedding_aligner_mean_shift_moves_by_the_anchors_mean_displacement():
    orig = cl.NodeEmbeddings.new_from_list(
        [(n(0), [0., 0.]), (n(1), [1., 0.]), (n(2), [10., 10.])], cl.Distance.Euclidean)
    translated = cl.NodeEmbeddings.new_from_list(
        [(n(0), [1., 1.]), (n(1), [3., 1.]), (n(2), [-50., -50.])], cl.Distance.Euclidean)
    ann = cl.EmbAnn(orig, 2, 2, seed=1)
    aligner = cl.EmbeddingAligner(2, method="mean_shift")
    assert repr(aligner) == "EmbeddingAligner<NumNodes=2, RandomNodes=0, Method=mean_shift>"
    # Its two nearest anchors moved by (1, 1) and (2, 1).
    assert aligner.align(orig, ann, translated, cl.Query.embedding([0.5, 0.]), seed=1) == [2.0, 1.0]
    assert aligner.bulk_align(orig, ann, translated, [cl.Query.embedding([0.5, 0.])], seed=1) == [[2.0, 1.0]]


@pytest.mark.parametrize("kwargs", [dict(method="median"), dict(method="mean_shift", alpha=0.1),
                                    dict(method="mean_shift", max_iters=5)])
def test_embedding_aligner_rejects_bad_methods(kwargs):
    with pytest.raises(ValueError):
        cl.EmbeddingAligner(3, **kwargs)


# Graph IO


def test_empty_edge_file(tmp_path):
    path = tmp_path / "empty.edges"
    path.touch()
    g = cl.Graph.load(str(path), cl.EdgeType.Directed)
    assert g.nodes() == 0
    g.save(str(tmp_path / "empty.out"))


# Optimizers


@pytest.mark.parametrize("weight_decay", [-0.1, float("nan"), float("inf")])
def test_adamw_rejects_invalid_weight_decay(weight_decay):
    with pytest.raises(ValueError):
        cl.Optimizer.adamw(weight_decay)


def test_optimizer_repr():
    assert repr(cl.Optimizer.adam()) == "Optimizer.adam()"
    assert repr(cl.Optimizer.adamw()) == "Optimizer.adamw(weight_decay=0.001)"
    assert repr(cl.Optimizer.rowwise_adam()) == "Optimizer.rowwise_adam()"
    assert repr(cl.Optimizer.rowwise_adagrad()) == "Optimizer.rowwise_adagrad()"


@pytest.mark.parametrize("optimizer", [None, cl.Optimizer.adam(), cl.Optimizer.adamw(0.1),
                                       cl.Optimizer.rowwise_adam(), cl.Optimizer.rowwise_adagrad()])
def test_embedding_propagator_accepts_optimizer(graph, optimizer):
    ep = cl.EmbeddingPropagator(dims=4, passes=2, valid_pct=0.0, indicator=False,
                                optimizer=optimizer)
    feats = ep.learn_features(graph, cl.FeatureSet.new_from_graph(graph))
    assert feats.dims() == 4


def _adam_reference(kind, weights, updates, alpha):
    """The spec's update rules, in float64: only rows with a gradient are touched; t is the
    1-based update count."""
    b1, b2, eps = 0.9, 0.999, 1e-8
    w = [list(r) for r in weights]
    m = [[0.0] * len(r) for r in weights]
    v = [[0.0] * len(r) for r in weights]
    row_v = [0.0] * len(weights)
    for t, update in enumerate(updates, start=1):
        for row, g in update.items():
            mean_sq = sum(x * x for x in g) / len(g)
            if kind == "rowwise_adagrad":
                row_v[row] += mean_sq
                for d, x in enumerate(g):
                    w[row][d] -= alpha * x / (math.sqrt(row_v[row]) + eps)
                continue
            row_v[row] = b2 * row_v[row] + (1 - b2) * mean_sq
            for d, x in enumerate(g):
                m[row][d] = b1 * m[row][d] + (1 - b1) * x
                v[row][d] = b2 * v[row][d] + (1 - b2) * x * x
                second = row_v[row] if kind == "rowwise_adam" else v[row][d]
                w[row][d] -= alpha * (m[row][d] / (1 - b1 ** t)) / (math.sqrt(second / (1 - b2 ** t)) + eps)
    return w


@pytest.mark.parametrize("kind,optimizer", [("adam", cl.Optimizer.adam()), ("adam", cl.Optimizer.adamw(0.5)),
                                            ("rowwise_adam", cl.Optimizer.rowwise_adam()),
                                            ("rowwise_adagrad", cl.Optimizer.rowwise_adagrad())])
def test_optimizer_apply_matches_the_update_rules(kind, optimizer):
    weights = [[1.0, 2.0, -1.0], [0.5, -0.5, 0.25], [3.0, 3.0, 3.0]]
    updates = [{0: [0.5, -1.5, 0.1]}, {0: [2.0, 0.25, -0.3], 1: [-1.0, 0.5, 0.75]}, {1: [0.2, 0.1, -2.0]}]
    got = optimizer.apply(weights, updates, 0.1)
    want = _adam_reference(kind, weights, updates, 0.1)
    for g_row, w_row in zip(got, want):
        assert g_row == pytest.approx(w_row, abs=1e-5)
    assert got[2] == weights[2], "a row without a gradient isn't touched"


def test_optimizer_apply_checks_shapes():
    for bad in [([], [{}]), ([[1.0], [1.0, 2.0]], []), ([[1.0, 2.0]], [{1: [0.1, 0.1]}]), ([[1.0, 2.0]], [{0: [0.1]}])]:
        with pytest.raises(ValueError):
            cl.Optimizer.adam().apply(*bad, 0.1)


def test_learning_rate_is_the_trainers_schedule():
    alpha, total = 0.5, 100
    low = alpha / 100
    assert cl.learning_rate("constant", alpha, 7, total) == pytest.approx(alpha)
    # Linear warmup over the first fifth of the updates, then a cosine back down.
    assert cl.learning_rate("cosine", alpha, 10, total) == pytest.approx(low + 0.5 * (alpha - low))
    assert cl.learning_rate("cosine", alpha, 20, total) == pytest.approx(alpha)
    want = low + 0.5 * (alpha - low) * (1 + math.cos(math.pi * 40 / 80))
    assert cl.learning_rate("cosine", alpha, 60, total) == pytest.approx(want)
    assert cl.learning_rate("cosine", alpha, total, total) == pytest.approx(low)
    with pytest.raises(ValueError):
        cl.learning_rate("linear", alpha, 1, total)


# Embedding Propagation training options


@pytest.mark.parametrize("kwargs", [dict(lr_schedule="linear"), dict(init="xavier")])
def test_embedding_propagator_rejects_unknown_options(kwargs):
    with pytest.raises(ValueError):
        cl.EmbeddingPropagator(**kwargs)


@pytest.mark.parametrize("lr_schedule", ["cosine", "constant"])
@pytest.mark.parametrize("init", ["unit", "glorot"])
def test_embedding_propagator_schedules_and_inits(graph, lr_schedule, init):
    ep = cl.EmbeddingPropagator(dims=4, passes=2, valid_pct=0.0, indicator=False,
                                lr_schedule=lr_schedule, init=init)
    feats = ep.learn_features(graph, cl.FeatureSet.new_from_graph(graph))
    assert feats.dims() == 4


@pytest.mark.parametrize("update_frequency", ["batch", "epoch"])
def test_embedding_propagator_update_frequency(graph, update_frequency):
    ep = cl.EmbeddingPropagator(dims=4, passes=2, indicator=False, valid_pct=0.0,
                                update_frequency=update_frequency)
    fe = ep.learn_features(graph, cl.FeatureSet.new_from_graph(graph))
    assert fe.dims() == 4


def test_embedding_propagator_rejects_unknown_update_frequency():
    with pytest.raises(ValueError, match="update_frequency"):
        cl.EmbeddingPropagator(update_frequency="step")


# Fast embedding export


def test_write_embeddings_round_trips(tmp_path):
    np = pytest.importorskip("numpy")
    keys = [("q", "a"), ("p", "b b"), ("q", "c")]
    values = np.array([[1.5, -2.25], [1e-8, 3.0e7], [0.1, 2.0 / 3.0]], dtype=np.float32)
    for name in ("out.emb", "out.emb.gz"):
        path = str(tmp_path / name)
        cl.write_embeddings(path, keys, values)
        loaded = cl.NodeEmbeddings.load(path, cl.Distance.Cosine)
        assert len(loaded) == 3
        for key, row in zip(keys, values):
            assert loaded.get_embedding(key) == [float(x) for x in row]


def _lists(graph, k, **kwargs):
    import struct
    nodes, weights = cl.ppr_lists(graph, k, 500, 0.5, indicator=False, **kwargs)
    count = graph.nodes() * k
    assert len(nodes) == 8 * count and len(weights) == 4 * count
    return (struct.unpack(f"<{count}q", nodes), struct.unpack(f"<{count}f", weights))


def test_ppr_lists_are_normalised_and_exclude_the_start(graph):
    k = 3
    nodes, weights = _lists(graph, k)
    vocab = list(graph.vocab())
    for v in range(graph.nodes()):
        listed = [(nodes[v * k + i], weights[v * k + i]) for i in range(k) if weights[v * k + i] > 0]
        assert listed and abs(sum(w for _, w in listed) - 1) < 1e-5
        assert all(vocab[u] != vocab[v] for u, _ in listed)
        assert [w for _, w in listed] == sorted((w for _, w in listed), reverse=True)


def test_ppr_lists_other_type_only():
    gb = cl.GraphBuilder()
    for q in range(4):
        for p in range(q, q + 2):
            gb.add_edge(("q", str(q)), ("p", str(p)), 1.0, cl.EdgeType.Undirected)
    g = gb.build_graph()
    k = 3
    nodes, weights = _lists(g, k, other_type_only=True)
    vocab = list(g.vocab())
    for v in range(g.nodes()):
        for i in range(k):
            if weights[v * k + i] > 0:
                assert vocab[nodes[v * k + i]][0] != vocab[v][0]


@pytest.mark.parametrize("args", [(3, 500, 0.0), (3, 0, 0.5), (0, 500, 0.5)])
def test_ppr_lists_rejects_bad_arguments(graph, args):
    with pytest.raises(ValueError):
        cl.ppr_lists(graph, *args, indicator=False)


def test_write_embeddings_rejects_bad_shapes(tmp_path):
    np = pytest.importorskip("numpy")
    path = str(tmp_path / "bad.emb")
    with pytest.raises(ValueError):
        cl.write_embeddings(path, [("q", "a")], np.zeros(3, dtype=np.float32))
    with pytest.raises(ValueError):
        cl.write_embeddings(path, [("q", "a")], np.zeros((2, 3), dtype=np.float32))


def test_attention_aggregator_from_weights(tmp_path):
    # dims 2, 2 heads of width 1; with a zero output projection it pools to the mean.
    agg = cl.FeatureAggregator.Attention(2, 2, 1, [0.5] * 12, [0.0] * 4)
    assert repr(agg) == "FeatureAggregator<Attention<dims=2,heads=2,head_dims=1>>"
    fe = cl.NodeEmbeddings.new_from_list([(("f", "a"), [1.0, 0.0]), (("f", "b"), [0.0, 3.0])], cl.Distance.Cosine)
    assert cl.NodeEmbedder(agg).embed_adhoc([("f", "a"), ("f", "b")], fe) == [0.5, 1.5]
    path = str(tmp_path / "agg")
    agg.save(path)
    assert repr(cl.FeatureAggregator.load(path)) == repr(agg)


@pytest.mark.parametrize("args", [(2, 2, 1, [0.0] * 11, [0.0] * 4), (2, 2, 1, [0.0] * 12, [0.0] * 3),
                                  (2, 0, 1, [], []), (2, 2, 1, [float("nan")] * 12, [0.0] * 4)])
def test_attention_aggregator_rejects_bad_weights(args):
    with pytest.raises(ValueError):
        cl.FeatureAggregator.Attention(*args)


def test_attention_aggregator_needs_matching_feature_width():
    agg = cl.FeatureAggregator.Attention(2, 2, 1, [0.5] * 12, [0.0] * 4)
    fe = cl.NodeEmbeddings.new_from_list([(("f", "a"), [1.0, 0.0, 0.0])], cl.Distance.Cosine)
    with pytest.raises(ValueError):
        cl.NodeEmbedder(agg).embed_adhoc([("f", "a")], fe)


# Attention EP


def attention_features(graph):
    fs = cl.FeatureSet.new_from_graph(graph)
    for i, feats in enumerate([["a", "b"], ["b", "c"], ["c", "a", "d"], ["d"]]):
        fs.set_features(n(i), [("f", f) for f in feats])
    return fs


@pytest.mark.parametrize("update_frequency", ["batch", "epoch"])
def test_attention_ep_learns_an_aggregator(graph, tmp_path, update_frequency):
    ep = cl.EmbeddingPropagator(dims=6, passes=3, batch_size=2, valid_pct=0.0, indicator=False,
                                attention_heads=2, dense_alpha=0.01, update_frequency=update_frequency)
    with pytest.raises(ValueError, match="no weights"):
        ep.feature_aggregator()
    fs = attention_features(graph)
    fe = ep.learn_features(graph, fs)
    assert fe.dims() == 6
    agg = ep.feature_aggregator()
    assert repr(agg) == "FeatureAggregator<Attention<dims=6,heads=2,head_dims=8>>"
    path = str(tmp_path / "agg")
    agg.save(path)
    nodes = cl.NodeEmbedder(cl.FeatureAggregator.load(path)).embed_feature_set(fs, fe)
    assert nodes.dims() == 6 and all(map(math.isfinite, nodes.get_embedding(n(2))))


def test_attention_ep_warm_starts_from_an_aggregator(graph, tmp_path):
    fs = attention_features(graph)
    first = cl.EmbeddingPropagator(dims=6, passes=2, valid_pct=0.0, indicator=False, attention_heads=2)
    first.learn_features(graph, fs)
    path = str(tmp_path / "agg")
    first.feature_aggregator().save(path)
    saved = open(path).read()

    second = cl.EmbeddingPropagator(dims=6, passes=0, valid_pct=0.0, indicator=False, attention_heads=2)
    second.learn_features(graph, attention_features(graph), aggregator=cl.FeatureAggregator.load(path))
    second.feature_aggregator().save(path)
    assert open(path).read() == saved      # no passes: the weights are the warm start's

    wrong_dims = cl.EmbeddingPropagator(dims=4, passes=0, valid_pct=0.0, indicator=False, attention_heads=2)
    with pytest.raises(ValueError):
        wrong_dims.learn_features(graph, attention_features(graph), aggregator=cl.FeatureAggregator.load(path))
    averaged = cl.EmbeddingPropagator(dims=6, passes=0, valid_pct=0.0, indicator=False)
    with pytest.raises(ValueError):
        averaged.learn_features(graph, attention_features(graph), aggregator=cl.FeatureAggregator.load(path))
    assert repr(averaged.feature_aggregator()) == "FeatureAggregator<Averaged>"


@pytest.mark.parametrize("kwargs", [dict(attention_heads=0), dict(dense_alpha=-1.0)])
def test_attention_ep_rejects_bad_settings(kwargs):
    with pytest.raises(ValueError):
        cl.EmbeddingPropagator(**kwargs)


def test_attention_ep_has_no_packed_attention_options():
    with pytest.raises(TypeError):
        cl.EmbeddingPropagator(attention=4)
    with pytest.raises(TypeError):
        cl.EmbeddingPropagator(context_window=2)


# Bulk access for numpy (used by the GPU trainer)


def test_graph_csr_and_names(graph):
    import numpy as np
    offsets, targets, probs = (np.frombuffer(b, t) for b, t in zip(graph.csr(), (np.int64, np.int64, np.float32)))
    assert len(offsets) == graph.nodes() + 1 and offsets[-1] == len(targets) == len(probs)
    names = list(graph.vocab())
    for v in range(graph.nodes()):
        row = slice(offsets[v], offsets[v + 1])
        assert abs(probs[row].sum() - 1) < 1e-5
        nbrs, weights = graph.get_edges(names[v], normalized=True)
        assert sorted(names[int(u)] for u in targets[row]) == sorted(nbrs)
    assert graph.node_names() == [n for _, n in names]
    types, ids = graph.node_type_ids()
    assert [types[i] for i in np.frombuffer(ids, np.int64)] == [t for t, _ in names]


def test_feature_set_csr_dedup_shared_and_fill(tmp_path, graph):
    import numpy as np
    path = tmp_path / "f.txt"
    path.write_text("n\t0\tred red shoe\nn\t1\tshoe\n")
    plain = cl.FeatureSet.new_from_graph(graph)
    plain.load_into(str(path), cl.FeatureNamespace.node_type())
    assert plain.get_features(n(0)) == [("n", "red"), ("n", "red"), ("n", "shoe")]
    fs = cl.FeatureSet.new_from_graph(graph)
    fs.load_into(str(path), cl.FeatureNamespace.node_type_and_shared("w"), dedup=True)
    assert fs.get_features(n(0)) == [("n", "red"), ("w", "red"), ("n", "shoe"), ("w", "shoe")]
    fs.fill_missing_nodes()
    offsets, ids = (np.frombuffer(b, np.int64) for b in fs.csr())
    keys = fs.feature_keys()
    assert [keys[i] for i in ids[offsets[1]:offsets[2]]] == [("n", "shoe"), ("w", "shoe")]
    assert [keys[i] for i in ids[offsets[2]:offsets[3]]] == [("node", "2")]
    with pytest.raises(ValueError):
        cl.FeatureNamespace.node_type_and_shared("node")
    clash = cl.FeatureSet.new_from_graph(graph)
    with pytest.raises(ValueError, match="node type"):
        clash.load_into(str(path), cl.FeatureNamespace.node_type_and_shared("n"))


def test_write_embeddings_takes_keys_from_a_graph_or_feature_set(tmp_path, graph):
    import numpy as np
    rows = np.arange(graph.nodes() * 2, dtype=np.float32).reshape(-1, 2)
    path = str(tmp_path / "g.emb")
    cl.write_embeddings(path, graph, rows)
    loaded = cl.NodeEmbeddings.load(path, cl.Distance.Cosine)
    assert loaded.get_embedding(n(3)) == [6.0, 7.0]
    fs = cl.FeatureSet.new_from_graph(graph)
    fs.fill_missing_nodes()
    path = str(tmp_path / "f.emb")
    cl.write_embeddings(path, fs, rows)
    assert cl.NodeEmbeddings.load(path, cl.Distance.Cosine).get_embedding(fs.feature_keys()[1]) == [2.0, 3.0]


# Walkers and graph embedders


@pytest.mark.parametrize("restarts", [0.3, 2])
@pytest.mark.parametrize("weighted", [True, False])
def test_random_walker_walks(graph, restarts, weighted):
    walker = cl.RandomWalker(restarts, 200, beta=0.5)
    out = walker.walk(graph, n(0), seed=1, k=3, weighted=weighted)
    assert 0 < len(out) <= 3
    assert all(node in [n(i) for i in range(4)] for node, _ in out)
    assert [s for _, s in out] == sorted((s for _, s in out), reverse=True)
    assert out == walker.walk(graph, n(0), seed=1, k=3, weighted=weighted)


@pytest.mark.parametrize("sampling", [None, cl.EdgeSampling.Exact, cl.EdgeSampling.MetropolisHastings])
def test_random_walker_edge_sampling(sampling):
    # One step from a node whose edges weigh 1, 3 and 6: either way of sampling ranks them by weight
    # and scores them close to their share.
    builder = cl.GraphBuilder()
    for target, weight in (("a", 1.0), ("b", 3.0), ("c", 6.0)):
        builder.add_edge(("q", "x"), ("p", target), weight, cl.EdgeType.Directed)
    walker = cl.RandomWalker(1, 20000, beta=0.0) if sampling is None else cl.RandomWalker(1, 20000, beta=0.0, sampling=sampling)
    assert ("Exact" if sampling in (None, cl.EdgeSampling.Exact) else "MetropolisHastings") in repr(walker)
    scores = dict(walker.walk(builder.build_graph(), ("q", "x"), seed=3))
    assert sum(scores.values()) == pytest.approx(1.0, abs=1e-4)
    for target, share in (("a", 0.1), ("b", 0.3), ("c", 0.6)):
        assert scores[("p", target)] == pytest.approx(share, abs=0.05)


def test_random_path_is_seeded(graph):
    walks = cl.RandomPath(seed=1).rollout(graph, n(0), 3, 0.5, True)
    assert len(walks) == 3 and all(w[0] == n(0) for w in walks)
    assert walks == cl.RandomPath(seed=1).rollout(graph, n(0), 3, 0.5, True)


@pytest.mark.parametrize("ie", [lambda: cl.InstantEmbeddings.random_walk(8, 2, 20, 2.0, seed=1),
                                lambda: cl.InstantEmbeddings.sparse_ppr(8, 2, 0.3)])
def test_instant_embeddings_learn(graph, ie):
    out = ie().learn(graph)
    assert (out.len(), out.dims()) == (4, 8)
    assert list(out.vocab()) == list(graph.vocab())


# Settings the core now checks


def test_margin_loss_uses_at_least_one_negative():
    assert repr(cl.EPLoss.margin(1.0, 0)) == "EPLoss<MarginLoss(1.0, 1)>"


def _lists_setting():
    return cl.PprLists(2, 20, 3.0)


LISTWISE = {
    "listnet": lambda **kw: cl.EPLoss.listnet(0.5, _lists_setting(), cl.Negatives.sampled(2), **kw),
    "listnet passive": lambda **kw: cl.EPLoss.listnet(0.5, _lists_setting(), cl.Negatives.sampled(2), passive=True, **kw),
    "listmle": lambda **kw: cl.EPLoss.listmle(0.5, _lists_setting(), cl.Negatives.pool(3), **kw),
    "approxndcg": lambda **kw: cl.EPLoss.approxndcg(0.5, _lists_setting(), cl.Negatives.sampled(2), **kw),
    "lambdarank": lambda **kw: cl.EPLoss.lambdarank(0.5, _lists_setting(), cl.Negatives.sampled(2), **kw),
}


def test_the_separate_ppr_rank_learner_is_gone():
    assert not hasattr(cl, "PprRankLearner") and not hasattr(cl, "PprRankLoss")


@pytest.mark.parametrize("name", sorted(LISTWISE))
@pytest.mark.parametrize("sample", [None, cl.ListSample.by_weight(1), cl.ListSample.uniform(2)])
@pytest.mark.parametrize("attention_heads", [None, 2])
def test_embedding_propagator_learns_with_each_listwise_loss(graph, name, sample, attention_heads):
    ep = cl.EmbeddingPropagator(0.1, LISTWISE[name](sample=sample), 2, 4, 2, valid_pct=0.0, indicator=False,
                                attention_heads=attention_heads, max_features=2)
    feats = ep.learn_features(graph, cl.FeatureSet.new_from_graph(graph))
    assert feats.dims() == 4
    assert all(math.isfinite(x) for i in range(feats.len()) for x in feats[i][1])


@pytest.mark.parametrize("negatives", [cl.Negatives.sampled(2), cl.Negatives.pool(3)])
@pytest.mark.parametrize("geometry", ["euclidean", "poincare"])
def test_embedding_propagator_learns_with_infonce(graph, negatives, geometry):
    ep = cl.EmbeddingPropagator(0.1, cl.EPLoss.infonce(0.2, negatives, mask_neighbours=True), 2, 4, 2,
                                valid_pct=0.25, indicator=False, geometry=geometry)
    feats = ep.learn_features(graph, cl.FeatureSet.new_from_graph(graph))
    assert feats.dims() == 4


def test_new_losses_check_their_settings():
    lists, negatives = _lists_setting(), cl.Negatives.sampled(2)
    assert repr(cl.EPLoss.infonce(0.1, cl.Negatives.pool(64), True)) == \
        "EPLoss.infonce(temperature=0.1, negatives=Negatives.pool(64), mask_neighbours=True)"
    assert repr(cl.EPLoss.listnet(0.5, lists, negatives, sample=cl.ListSample.uniform(2))) == \
        ("EPLoss.listnet(temperature=0.5, lists=PprLists(k=2, walks=20, steps=3, beta=0.8, compression=1, "
         "other_type_only=False), negatives=Negatives.sampled(2), passive=False, sample=ListSample.uniform(2))")
    assert repr(cl.EPLoss.lambdarank(0.5, lists, negatives)).startswith("EPLoss.lambdarank(temperature=0.5, ")
    for bad in [lambda: cl.Negatives.sampled(0), lambda: cl.Negatives.pool(0), lambda: cl.ListSample.by_weight(0),
                lambda: cl.ListSample.uniform(0), lambda: cl.PprLists(0, 20, 3.0), lambda: cl.PprLists(2, 0, 3.0),
                lambda: cl.PprLists(2, 20, 0.0), lambda: cl.EPLoss.infonce(0.0, negatives),
                lambda: cl.EPLoss.infonce(float("nan"), negatives), lambda: cl.EPLoss.listmle(-1.0, lists, negatives),
                # A sample can't be longer than the lists.
                lambda: cl.EPLoss.listmle(0.5, lists, negatives, cl.ListSample.uniform(3))]:
        with pytest.raises(ValueError):
            bad()
    # Losses carry their own settings as typed values: no names, no default temperature.
    for bad in [lambda: cl.EPLoss.infonce(negatives=negatives), lambda: cl.EPLoss.listnet(lists, negatives),
                lambda: cl.EPLoss.infonce(0.1, 5), lambda: cl.EPLoss.listnet(0.5, lists, negatives, sample=2),
                lambda: cl.EmbeddingPropagator(loss="listnet")]:
        with pytest.raises(TypeError):
            bad()
    # Hard negatives don't combine with the listwise losses or a negative pool.
    for bad in [dict(loss=LISTWISE["listnet"](), hard_negatives=1), dict(loss=LISTWISE["listnet"](), nearest_negatives=1),
                dict(loss=cl.EPLoss.infonce(0.1, cl.Negatives.pool(4)), hard_negatives=1),
                dict(loss=cl.EPLoss.infonce(0.1, negatives), nearest_negatives=1)]:
        with pytest.raises(ValueError):
            cl.EmbeddingPropagator(**bad)


def _cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


T, H = [0.3, -0.8, 0.5, 0.1], [0.4, -0.6, 0.2, 0.3]
NEGS = [[-0.5, 0.9, 0.3, -0.2], [0.35, -0.7, 0.4, 0.2], [0.9, 1.0, -0.5, 0.5]]


def _numeric(f, x, h=1e-2):
    grad = []
    for i in range(len(x)):
        up, down = list(x), list(x)
        up[i] += h
        down[i] -= h
        grad.append((f(up) - f(down)) / (2 * h))
    return grad


def test_infonce_value_and_grads():
    loss = cl.EPLoss.infonce(0.2, cl.Negatives.sampled(3))
    value, d_t, d_h, d_negs = loss.value_and_grads(T, H, NEGS)
    sims = [_cosine(H, x) / 0.2 for x in [T] + NEGS]
    assert value == pytest.approx(-sims[0] + math.log(sum(math.exp(s) for s in sims)), abs=1e-5)
    assert d_h == pytest.approx(_numeric(lambda h: loss.value_and_grads(T, h, NEGS)[0], H), abs=5e-3)
    assert d_t == pytest.approx(_numeric(lambda t: loss.value_and_grads(t, H, NEGS)[0], T), abs=5e-3)
    assert len(d_negs) == 3 and all(len(g) == 4 for g in d_negs)

    # Excluded negatives are out of the softmax and get no gradient.
    value, _, _, d_negs = loss.value_and_grads(T, H, NEGS, excluded=[False, True, False])
    kept = [sims[0], sims[1], sims[3]]
    assert value == pytest.approx(-kept[0] + math.log(sum(math.exp(s) for s in kept)), abs=1e-5)
    assert d_negs[1] == [0.0] * 4 and any(d_negs[0]) and any(d_negs[2])

    # In the ball the similarity is the negative hyperbolic distance of the mapped vectors.
    ball, _, d_h, _ = loss.value_and_grads(T, H, NEGS, geometry="poincare", curvature=0.7, max_tangent_norm=2.0)
    assert math.isfinite(ball) and ball != pytest.approx(value)
    numeric = _numeric(lambda h: loss.value_and_grads(T, h, NEGS, "poincare", 0.7, 2.0)[0], H)
    assert d_h == pytest.approx(numeric, abs=5e-3)


def test_value_and_grads_covers_the_other_losses_and_checks_its_arguments():
    value, d_t, d_h, d_negs = cl.EPLoss.starspace(0.5, 3).value_and_grads(T, H, NEGS)
    terms = [0.5 - (_cosine(T, H) - _cosine(H, x)) for x in NEGS]
    terms = [t for t in terms if t > 0]
    assert value == pytest.approx(sum(terms) / len(terms), abs=1e-5)
    assert len(d_t) == len(d_h) == 4 and len(d_negs) == 3
    for bad in [lambda: cl.EPLoss.starspace(0.5, 3).value_and_grads(T[:3], H, NEGS),
                lambda: cl.EPLoss.starspace(0.5, 3).value_and_grads(T, H, NEGS, excluded=[True]),
                lambda: cl.EPLoss.rank(0.5, 3).value_and_grads(T, H, NEGS, geometry="poincare"),
                lambda: cl.EPLoss.starspace(0.5, 3).value_and_grads(T, H, NEGS, geometry="sphere"),
                lambda: LISTWISE["listnet"]().value_and_grads(T, H, NEGS),
                lambda: cl.EPLoss.starspace(0.5, 3).list_value_and_grads(H, NEGS, [1.0, 0.0, 0.0])]:
        with pytest.raises(ValueError):
            bad()


def test_listwise_value_and_grads():
    items, weights = [T] + NEGS, [0.6, 0.4, 0.0, 0.0]
    logits = [_cosine(H, x) / 0.5 for x in items]
    log_z = math.log(sum(math.exp(l) for l in logits))

    value, d_h, d_items = LISTWISE["listnet"]().list_value_and_grads(H, items, weights)
    assert value == pytest.approx(-(0.6 * (logits[0] - log_z) + 0.4 * (logits[1] - log_z)), abs=1e-5)
    assert len(d_h) == 4 and len(d_items) == 4

    # ListMLE: each positive against itself and everything after it.
    value = LISTWISE["listmle"]().list_value_and_grads(H, items, weights)[0]
    want = sum(math.log(sum(math.exp(l) for l in logits[i:])) - logits[i] for i in range(2))
    assert value == pytest.approx(want, abs=1e-5)

    # ApproxNDCG: smooth ranks from sigmoids of the logit gaps, with no further temperature.
    gain = [2 ** w - 1 for w in weights]
    idcg = sum(g / math.log2(2 + r) for r, g in enumerate(sorted(gain, reverse=True)))
    dcg = 0.0
    for i in range(2):
        rank = 1 + sum(1 / (1 + math.exp(-(logits[j] - logits[i]))) for j in range(4) if j != i)
        dcg += gain[i] / math.log2(1 + rank)
    value = LISTWISE["approxndcg"]().list_value_and_grads(H, items, weights)[0]
    assert value == pytest.approx(1 - dcg / idcg, abs=1e-5)

    # LambdaRank: the logistic loss of each pair, weighted by its |delta NDCG| at the current ranks.
    order = sorted(range(4), key=lambda i: -logits[i])
    discount = {i: 1 / math.log2(2 + r) for r, i in enumerate(order)}
    want = sum((gain[i] - gain[j]) * abs(discount[i] - discount[j]) / idcg * math.log(1 + math.exp(logits[j] - logits[i]))
               for i in range(4) for j in range(4) if gain[i] > gain[j])
    value = LISTWISE["lambdarank"]().list_value_and_grads(H, items, weights)[0]
    assert value == pytest.approx(want, abs=1e-5)

    for name in sorted(LISTWISE):
        loss = LISTWISE[name]()
        for geometry in [dict(), dict(geometry="poincare", curvature=0.7)]:
            value, d_h, d_items = loss.list_value_and_grads(H, items, weights, **geometry)
            numeric = _numeric(lambda h: loss.list_value_and_grads(h, items, weights, **geometry)[0], H)
            assert d_h == pytest.approx(numeric, abs=5e-3), name
            # An excluded item isn't scored; an empty list costs nothing.
            dropped = loss.list_value_and_grads(H, items, weights, excluded=[False, False, True, False], **geometry)
            assert dropped[0] == pytest.approx(loss.list_value_and_grads(H, items[:2] + items[3:], [0.6, 0.4, 0.0], **geometry)[0])
            assert dropped[2][2] == [0.0] * 4
            assert loss.list_value_and_grads(H, items, [0.0] * 4, **geometry)[0] == 0.0
    with pytest.raises(ValueError):
        LISTWISE["listmle"]().list_value_and_grads(H, items, [0.0, 1.0, 0.0, 0.0])


# Dropout


@pytest.mark.parametrize("kwargs", [dict(embedding_dropout=0.3), dict(embedding_dropout=0.2, attention_heads=2),
                                    dict(attention_dropout=0.2, attention_heads=2)])
def test_embedding_propagator_trains_with_dropout(graph, kwargs):
    ep = cl.EmbeddingPropagator(dims=8, passes=2, batch_size=2, valid_pct=0.25, indicator=False, **kwargs)
    feats = ep.learn_features(graph, cl.FeatureSet.new_from_graph(graph))
    assert feats.dims() == 8
    assert all(math.isfinite(x) for i in range(feats.len()) for x in feats[i][1])


@pytest.mark.parametrize("kwargs", [dict(embedding_dropout=1.0), dict(embedding_dropout=-0.1),
                                    dict(attention_dropout=1.0, attention_heads=2),
                                    # Attention dropout needs attention.
                                    dict(attention_dropout=0.2)])
def test_embedding_propagator_rejects_bad_dropout(kwargs):
    with pytest.raises(ValueError):
        cl.EmbeddingPropagator(**kwargs)


# Zero-initialised offsets


def test_node_type_features_start_at_zero_under_a_shared_namespace(tmp_path):
    gb = cl.GraphBuilder()
    for q in range(4):
        gb.add_edge(("q", str(q)), ("p", str(q)), 1.0, cl.EdgeType.Undirected)
        gb.add_edge(("q", str(q)), ("p", str((q + 1) % 4)), 1.0, cl.EdgeType.Undirected)
    g = gb.build_graph()
    path = tmp_path / "words.features"
    path.write_text("".join(f"{t}\t{i}\tred item{i}\n" for t in "qp" for i in range(3)))

    def learn(namespace, passes):
        fs = cl.FeatureSet.new_from_graph(g)
        fs.load_into(str(path), namespace)
        ep = cl.EmbeddingPropagator(dims=4, passes=passes, valid_pct=0.0, indicator=False, batch_size=2,
                                    loss=cl.EPLoss.starspace(0.5, 2), alpha=0.05)
        return fs, ep.learn_features(g, fs)

    fs, fe = learn(cl.FeatureNamespace.node_type_and_shared("word"), 0)
    rows = {key: fe[i][1] for i, key in enumerate(fs.feature_keys())}
    assert len(rows) == 4 * 3 + 2
    for (namespace, name), row in rows.items():
        # The offsets (features named by a node type) start at zero; the shared features and the
        # two featureless nodes' own features start random.
        assert (row == [0.0] * 4) == (namespace in "qp"), (namespace, name)
    assert sum(1 for key in rows if key[0] == "node") == 2

    # They train away from zero, and without a shared namespace nothing starts there.
    fs, fe = learn(cl.FeatureNamespace.node_type_and_shared("word"), 20)
    moved = [any(fe[i][1]) for i, key in enumerate(fs.feature_keys()) if key[0] in "qp"]
    assert sum(moved) > len(moved) // 2
    fs, fe = learn(cl.FeatureNamespace.node_type(), 0)
    assert all(any(fe[i][1]) for i in range(fe.len()))


# Settings


def _propagators():
    lists = cl.PprLists(5, 30, 0.3, beta=0.5, compression=2.0, other_type_only=True)
    sampled, pool = cl.Negatives.sampled(3), cl.Negatives.pool(16)
    losses = [
        cl.EPLoss.margin(1.5, 2), cl.EPLoss.contrastive(0.9, 0.1, 3), cl.EPLoss.starspace(0.5, 4),
        cl.EPLoss.rank(0.7, 5), cl.EPLoss.rankspace(0.8, 6), cl.EPLoss.ppr(1.0, 3, 0.25),
        cl.EPLoss.infonce(0.1, sampled), cl.EPLoss.infonce(0.07, pool, mask_neighbours=True),
        cl.EPLoss.listnet(0.2, lists, sampled), cl.EPLoss.listnet(0.2, lists, pool, passive=True, sample=cl.ListSample.by_weight(2)),
        cl.EPLoss.listmle(0.3, cl.PprLists(4, 10, 3.0), sampled, cl.ListSample.uniform(4)),
        cl.EPLoss.approxndcg(0.4, lists, pool), cl.EPLoss.lambdarank(1.0, lists, sampled),
    ]
    out = [cl.EmbeddingPropagator(), cl.EmbeddingPropagator(indicator=False)]
    out += [cl.EmbeddingPropagator(loss=loss) for loss in losses]
    out += [cl.EmbeddingPropagator(optimizer=o) for o in [cl.Optimizer.adam(), cl.Optimizer.adamw(0.02),
                                                          cl.Optimizer.rowwise_adam(), cl.Optimizer.rowwise_adagrad()]]
    out += [
        cl.EmbeddingPropagator(0.01, cl.EPLoss.starspace(0.5, 5), 128, 64, 7, 11, max_nodes=10, max_features=0.5,
                               weighted_neighbor_sampling=True, weighted_neighbor_averaging=True,
                               loss_weighting=cl.LossWeighting.Exponential(0.5), valid_pct=0.05,
                               nearest_negatives=2, negative_pool=32, random_negatives_from_pool=False,
                               negative_types="q=p;p=q", attention_heads=4,
                               dense_alpha=0.002, noise=0.1, lr_schedule="constant", init="glorot",
                               update_frequency="epoch", geometry="poincare", curvature=0.5, max_tangent_norm=3.0,
                               embedding_dropout=0.1, attention_dropout=0.2),
        cl.EmbeddingPropagator(loss=cl.EPLoss.starspace(0.5, 5), nearest_negatives=2, negative_pool=32),
        cl.EmbeddingPropagator(loss_weighting=cl.LossWeighting.Log(), hard_negatives=2, geometry="poincare"),
    ]
    return out


def test_settings_round_trip_for_every_variant():
    import json
    for ep in _propagators():
        settings = ep.settings()
        again = cl.EmbeddingPropagator.from_settings(settings)
        assert again.settings() == settings
        assert repr(again).replace("indicator: false", "indicator: true") == repr(ep).replace("indicator: false", "indicator: true")
        # Plain values: the settings survive JSON.
        assert cl.EmbeddingPropagator.from_settings(json.loads(json.dumps(settings))).settings() == settings


def test_settings_are_the_constructor_keywords_with_plain_values():
    assert cl.EmbeddingPropagator().settings() == {
        "alpha": 0.9, "loss": {"type": "margin", "gamma": 1.0, "negatives": 1}, "batch_size": 50, "dims": 100,
        "passes": 100, "seed": cl.EmbeddingPropagator().settings()["seed"], "max_nodes": None,
        "weighted_neighbor_sampling": False, "weighted_neighbor_averaging": False, "max_features": None,
        "loss_weighting": None, "valid_pct": 0.1, "hard_negatives": 0, "nearest_negatives": None,
        "negative_pool": None, "random_negatives_from_pool": None, "negative_types": None, "attention_heads": None,
        "dense_alpha": 0.001,
        "noise": 0.0, "optimizer": {"type": "adam"}, "lr_schedule": "cosine", "init": "unit",
        "update_frequency": "batch", "geometry": "euclidean", "curvature": None, "max_tangent_norm": None,
        "embedding_dropout": 0.0, "attention_dropout": 0.0,
    }
    full = _propagators()[-3].settings()
    assert full["loss"] == {"type": "starspace", "gamma": 0.5, "negatives": 5}
    assert (full["max_nodes"], full["max_features"], full["seed"], full["dims"]) == (10, 0.5, 11, 64)
    assert full["loss_weighting"] == {"type": "exponential", "weight": 0.5}
    assert (full["hard_negatives"], full["nearest_negatives"], full["negative_pool"]) == (0, 2, 32)
    assert full["random_negatives_from_pool"] is False
    assert _propagators()[-2].settings()["random_negatives_from_pool"] is True
    assert (full["geometry"], full["curvature"], full["max_tangent_norm"]) == ("poincare", 0.5, 3.0)
    assert (full["embedding_dropout"], full["attention_dropout"], full["attention_heads"]) == (0.1, 0.2, 4)
    last = _propagators()[-1].settings()
    assert (last["loss_weighting"], last["hard_negatives"], last["curvature"]) == ({"type": "log"}, 2, 1.0)

    lists = cl.PprLists(5, 30, 0.3, beta=0.5, compression=2.0, other_type_only=True)
    loss = cl.EPLoss.listnet(0.2, lists, cl.Negatives.pool(16), passive=True, sample=cl.ListSample.by_weight(2))
    assert cl.EmbeddingPropagator(loss=loss, optimizer=cl.Optimizer.adamw(0.02)).settings()["loss"] == {
        "type": "listnet", "temperature": 0.2,
        "lists": {"k": 5, "walks": 30, "steps": 0.3, "beta": 0.5, "compression": 2.0, "other_type_only": True},
        "negatives": {"type": "pool", "size": 16}, "sample": {"type": "by_weight", "m": 2}, "passive": True}
    mle = cl.EPLoss.listmle(0.3, cl.PprLists(4, 10, 3.0), cl.Negatives.sampled(3))
    assert cl.EmbeddingPropagator(loss=mle).settings()["loss"] == {
        "type": "listmle", "temperature": 0.3,
        "lists": {"k": 4, "walks": 10, "steps": 3, "beta": 0.8, "compression": 1.0, "other_type_only": False},
        "negatives": {"type": "sampled", "n": 3}, "sample": None}
    assert cl.EmbeddingPropagator(loss=cl.EPLoss.infonce(0.1, cl.Negatives.sampled(3))).settings()["loss"] == {
        "type": "infonce", "temperature": 0.1, "negatives": {"type": "sampled", "n": 3}, "mask_neighbours": False}
    assert cl.EmbeddingPropagator(optimizer=cl.Optimizer.adamw(0.02)).settings()["optimizer"] == {
        "type": "adamw", "weight_decay": 0.02}


def test_from_settings_defaults_and_rejections():
    default = cl.EmbeddingPropagator().settings()
    assert cl.EmbeddingPropagator.from_settings({}).settings() == default
    assert cl.EmbeddingPropagator.from_settings({"dims": 8}, indicator=False).settings() == {**default, "dims": 8}
    infonce = {"type": "infonce", "temperature": 0.1, "negatives": {"type": "sampled", "n": 3}}
    assert cl.EmbeddingPropagator.from_settings({"loss": infonce}).settings()["loss"]["mask_neighbours"] is False
    lists = {"k": 4, "walks": 10, "steps": 3}
    for bad in [
        {"dim": 8}, {"indicator": False}, {3: 4},
        {"loss": {"type": "hinge", "gamma": 1.0}}, {"loss": {"gamma": 1.0}}, {"loss": "margin"},
        {"loss": {"type": "margin", "gamma": 1.0, "margin": 2.0}}, {"loss": {"type": "margin"}},
        {"loss": {**infonce, "negatives": {"type": "batch", "n": 3}}},
        {"loss": {**infonce, "negatives": {"type": "sampled", "size": 3}}},
        {"loss": {"type": "infonce", "temperature": 0.1}},
        {"loss": {"type": "listmle", "temperature": 0.1, "negatives": infonce["negatives"]}},
        {"loss": {"type": "listmle", "temperature": 0.1, "negatives": infonce["negatives"], "lists": lists, "passive": True}},
        {"loss": {"type": "listmle", "temperature": 0.1, "negatives": infonce["negatives"], "lists": {**lists, "seed": 1}}},
        {"loss": {"type": "listmle", "temperature": 0.1, "negatives": infonce["negatives"], "lists": lists,
                  "sample": {"type": "top", "m": 2}}},
        {"optimizer": {"type": "sgd"}}, {"optimizer": {"type": "adam", "weight_decay": 0.1}}, {"optimizer": "adam"},
        {"loss_weighting": {"type": "sqrt"}}, {"loss_weighting": {"type": "exponential"}},
        {"dims": "eight"}, {"lr_schedule": "linear"}, {"embedding_dropout": 1.5},
    ]:
        with pytest.raises(ValueError):
            cl.EmbeddingPropagator.from_settings(bad)


@pytest.mark.parametrize("kwargs", [dict(alpha=0.0), dict(batch_size=0), dict(dims=0), dict(valid_pct=1.0),
                                    dict(noise=-1.0), dict(dense_alpha=float("nan"))])
def test_embedding_propagator_rejects_untrainable_settings(kwargs):
    with pytest.raises(ValueError):
        cl.EmbeddingPropagator(**kwargs)


@pytest.mark.parametrize("make", [lambda: cl.SparsePPR(float("nan")),
                                  lambda: cl.InstantEmbeddings.sparse_ppr(8, 2, float("nan"))])
def test_sparse_ppr_rejects_nan_restarts(make):
    with pytest.raises(ValueError):
        make()


# VPCG


@pytest.fixture
def user_items():
    """Users u1, u2 and items i1..i3; only the items have features."""
    gb = cl.GraphBuilder()
    for u, i in [("u1", "i1"), ("u1", "i2"), ("u2", "i2"), ("u2", "i3")]:
        gb.add_edge(("user", u), ("item", i), 1.0, cl.EdgeType.Undirected)
    g = gb.build_graph()
    fs = cl.FeatureSet.new_from_graph(g)
    for i in ["i1", "i2", "i3"]:
        fs.set_features(("item", i), [("w", i), ("w", "shared")])
    return g, fs


def test_vpcg_feature_mappings(user_items):
    g, fs = user_items
    maps = cl.VpcgEmbedder(10, 2, 8).learn_feature_mapping(g, fs, "user")
    # Users were given a feature of their own first.
    assert fs.num_features() == 6
    u1 = maps.get_feature_map(("user", "u1"))
    assert sorted(fs[f][1] for f, _ in u1) == ["i1", "i2", "shared"]
    assert math.isclose(sum(w * w for _, w in u1), 1.0, rel_tol=1e-5)
    assert maps[list(g.vocab()).index(("user", "u1"))] == u1
    with pytest.raises(KeyError):
        maps.get_feature_map(("user", "zzz"))
    with pytest.raises(IndexError):
        maps[len(g)]


@pytest.mark.parametrize("start", ["user", ["user"]])
def test_vpcg_learn_embeddings(user_items, start):
    g, fs = user_items
    ne = cl.VpcgEmbedder(10, 3, 8, feature_weight=cl.FeatureWeight.IDF).learn(g, fs, start)
    assert (ne.len(), ne.dims()) == (len(g), 8)
    assert list(ne.vocab()) == list(g.vocab())
    assert ne.get_distance() == cl.Distance.Cosine


def test_vpcg_rejects_misaligned_features(user_items, tmp_path):
    g, _ = user_items
    # The feature file lists the graph's nodes in a different order.
    path = tmp_path / "feats_reordered"
    path.write_text("".join(f"{t}\t{name}\tf{name}\n" for t, name in reversed(list(g.vocab()))))
    fs = cl.FeatureSet.new_from_file(str(path))
    before = fs.num_features()
    vpcg = cl.VpcgEmbedder(10, 2, 8)
    with pytest.raises(ValueError):
        vpcg.learn_feature_mapping(g, fs, "user")
    with pytest.raises(ValueError):
        vpcg.learn(g, fs, "user")
    assert fs.num_features() == before


@pytest.mark.parametrize("args", [(0, 2, 8), (10, 2, 0)])
def test_vpcg_unembeddable_settings_raise(user_items, args):
    # Keeping no terms leaves nodes without features; 0 dims has nowhere to hash them.
    g, fs = user_items
    with pytest.raises(ValueError):
        cl.VpcgEmbedder(*args).learn(g, fs, "user")


# FastRP


def test_fastrp_defaults_and_shape(graph):
    f = cl.FastRPEmbedder(16, indicator=False)
    assert "Weights=[0.0, 0.0, 1.0, 1.0]" in repr(f)
    ne = f.learn(graph)
    assert (ne.len(), ne.dims()) == (len(graph), 16)
    assert list(ne.vocab()) == list(graph.vocab())
    assert ne.get_distance() == cl.Distance.Cosine


def test_fastrp_is_seeded(graph):
    a = cl.FastRPEmbedder(16, seed=3, indicator=False).learn(graph)
    b = cl.FastRPEmbedder(16, seed=3, indicator=False).learn(graph)
    c = cl.FastRPEmbedder(16, seed=4, indicator=False).learn(graph)
    assert a.get_embedding(n(2)) == b.get_embedding(n(2))
    assert a.get_embedding(n(2)) != c.get_embedding(n(2))


def test_fastrp_weights_pick_the_terms(graph):
    # One weight, no propagation: each node's own unit-length random vector.
    own = cl.FastRPEmbedder(64, weights=[1.0], indicator=False).learn(graph)
    assert math.isclose(sum(x * x for x in own.get_embedding(n(0))), 1.0, rel_tol=1e-5)
    # Node 3's only neighbour is 2, so one hop out it is 2's own vector.
    hop = cl.FastRPEmbedder(64, weights=[0.0, 1.0], indicator=False).learn(graph)
    for x, y in zip(hop.get_embedding(n(3)), own.get_embedding(n(2))):
        assert math.isclose(x, y, abs_tol=1e-6)


def test_fastrp_with_features(user_items):
    g, fs = user_items
    before = fs.num_features()
    ne = cl.FastRPEmbedder(32, weights=[1.0], indicator=False).learn(g, fs, feature_dims=32)
    # Items share the feature "shared"; users have no features, so their vectors are zeros.
    assert all(x == 0.0 for x in ne.get_embedding(("user", "u1")))
    assert any(x != 0.0 for x in ne.get_embedding(("item", "i1")))
    # FastRP reads the features without adding any.
    assert fs.num_features() == before
    half = cl.FastRPEmbedder(32, indicator=False).learn(g, fs)
    assert half.dims() == 32


@pytest.mark.parametrize("kwargs", [
    {"dims": 0}, {"dims": 8, "weights": []}, {"dims": 8, "weights": [0.0, 0.0]},
    {"dims": 8, "weights": [1.0, float("nan")]}, {"dims": 8, "sparsity": 0.5},
    {"dims": 8, "normalization_strength": float("inf")},
])
def test_fastrp_rejects_bad_settings(kwargs):
    with pytest.raises(ValueError):
        cl.FastRPEmbedder(**kwargs)


def test_fastrp_checks_learn_arguments(graph, user_items):
    g, fs = user_items
    f = cl.FastRPEmbedder(8, indicator=False)
    with pytest.raises(ValueError, match="needs features"):
        f.learn(graph, feature_dims=4)
    for fd in (0, 9):
        with pytest.raises(ValueError):
            f.learn(g, fs, feature_dims=fd)
    with pytest.raises(ValueError):
        f.learn(graph, fs)  # features built from another graph


# PolicyEvaluation's optimize checks


def test_policy_evaluation_needs_its_own_graph(graph):
    gb = cl.GraphBuilder()
    for a, b in [(0, 1), (1, 2), (2, 0), (2, 3)]:
        gb.add_edge(n(a), n(b), 1.0, cl.EdgeType.Undirected)
    twin = gb.build_graph()
    pe = cl.PolicyEvaluation(graph)
    with pytest.raises(ValueError, match="different graph"):
        pe.optimize(twin, indicator=False)


def test_policy_evaluation_copies_shared_graphs_only_when_told(graph):
    pe = cl.PolicyEvaluation(graph)
    pe.set_reward(n(3), 1.0)
    before = graph.get_edges(n(2), normalized=True)
    smci = cl.Smci(graph)  # holds a reference to the graph
    with pytest.raises(RuntimeError, match="no_copy=False"):
        pe.optimize(graph, indicator=False)
    assert graph.get_edges(n(2), normalized=True) == before
    pe.optimize(graph, no_copy=False, indicator=False)
    assert graph.get_edges(n(2), normalized=True) != before
    del smci


def test_poincare_distance():
    d = cl.PoincareDistance(1.0)
    assert d.curvature == 1.0 and d == cl.PoincareDistance(1.0)
    # d(0, (r, 0)) = 2 artanh(r) at curvature 1.
    assert math.isclose(d.compute([0.0, 0.0], [0.5, 0.0]), 2 * math.atanh(0.5), rel_tol=1e-5)
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            cl.PoincareDistance(bad)
    ne = cl.NodeEmbeddings.new_from_list([(n(0), [0.1, 0.2]), (n(1), [-0.3, 0.1])], cl.PoincareDistance(0.5))
    assert isinstance(ne.get_distance(), cl.PoincareDistance) and ne.get_distance().curvature == 0.5
    assert isinstance(cl.NodeEmbeddings.new_from_list([(n(0), [1.0])], cl.Distance.Cosine).get_distance(), cl.Distance)


def test_aggregator_geometry_round_trips(tmp_path):
    agg = cl.FeatureAggregator.Averaged().with_geometry("poincare", 0.3, 2.0)
    assert agg.geometry == "poincare" and math.isclose(agg.curvature, 0.3, rel_tol=1e-6)
    assert cl.FeatureAggregator.Averaged().geometry == "euclidean"
    assert cl.FeatureAggregator.Averaged().curvature is None
    path = str(tmp_path / "agg")
    agg.save(path)
    loaded = cl.FeatureAggregator.load(path)
    assert repr(loaded) == repr(agg) and math.isclose(loaded.curvature, 0.3, rel_tol=1e-6)
    with pytest.raises(ValueError):
        cl.FeatureAggregator.Averaged().with_geometry("euclidean", 1.0)
    with pytest.raises(ValueError):
        cl.FeatureAggregator.Averaged().with_geometry("spherical")


def test_poincare_embedder_maps_into_the_ball():
    fe = cl.NodeEmbeddings.new_from_list([(("f", "a"), [3.0, 0.0]), (("f", "b"), [0.0, 4.0])], cl.Distance.Cosine)
    embedder = cl.NodeEmbedder(cl.FeatureAggregator.Averaged().with_geometry("poincare", 1.0))
    x = embedder.embed_adhoc([("f", "a"), ("f", "b")], fe)
    # exp0 of the mean (1.5, 2): radius tanh(|v|) = tanh(2.5) along (0.6, 0.8).
    r = math.tanh(2.5)
    assert all(math.isclose(a, b, rel_tol=1e-5) for a, b in zip(x, [0.6 * r, 0.8 * r]))


def test_embedding_propagator_geometry_options():
    ep = cl.EmbeddingPropagator(geometry="poincare", curvature=0.3, max_tangent_norm=2.0,
                                loss=cl.EPLoss.starspace(1.0, 3), indicator=False)
    assert "Poincare" in repr(ep)
    for kwargs in [dict(geometry="spherical"), dict(curvature=0.3),
                   dict(geometry="poincare", curvature=0.0),
                   dict(geometry="poincare", max_tangent_norm=-1.0),
                   dict(geometry="poincare", loss=cl.EPLoss.rank(0.5, 3))]:
        with pytest.raises(ValueError):
            cl.EmbeddingPropagator(indicator=False, **kwargs)


def test_embedding_propagator_negative_options(tmp_path):
    ep = cl.EmbeddingPropagator(nearest_negatives=2, negative_pool=16, negative_types="query=product;product=query",
                                loss=cl.EPLoss.margin(1.0, 2), indicator=False)
    assert "Nearest" in repr(ep) and "query" in repr(ep)
    for kwargs in [dict(hard_negatives=2, nearest_negatives=2), dict(negative_pool=16),
                   dict(random_negatives_from_pool=True), dict(random_negatives_from_pool=False, hard_negatives=2),
                   dict(nearest_negatives=0), dict(nearest_negatives=4, negative_pool=2),
                   dict(nearest_negatives=2, loss=cl.EPLoss.rank(0.5, 3)),
                   dict(negative_types="query"), dict(negative_types=""),
                   dict(hard_negatives=2, negative_types="query=product")]:
        with pytest.raises(ValueError):
            cl.EmbeddingPropagator(indicator=False, **kwargs)

    # Two markets of queries and products; trains with typed, nearest negatives.
    path = tmp_path / "m.edges"
    path.write_text("".join(f"query\tq{c}{i}\tproduct\tp{c}{j}\t1\n"
                            for c in range(2) for i in range(4) for j in range(4)))
    graph = cl.Graph.load(str(path), cl.EdgeType.Undirected)
    features = cl.FeatureSet.new_from_graph(graph)
    ep = cl.EmbeddingPropagator(nearest_negatives=2, negative_pool=8, negative_types="query=product;product=query",
                                loss=cl.EPLoss.margin(1.0, 2), dims=4, passes=2, batch_size=4, valid_pct=0.0,
                                indicator=False)
    # Random negatives come from the same pool, every slot embedded once.
    assert "Pool" in repr(ep)
    assert len(ep.learn_features(graph, features)) == 16
    # Or each node's own, from the whole graph.
    own = cl.EmbeddingPropagator(nearest_negatives=2, negative_pool=8, random_negatives_from_pool=False,
                                 negative_types="query=product;product=query", loss=cl.EPLoss.margin(1.0, 2),
                                 dims=4, passes=2, batch_size=4, valid_pct=0.0, indicator=False)
    assert "Graph" in repr(own)
    assert len(own.learn_features(graph, cl.FeatureSet.new_from_graph(graph))) == 16
    # Types the graph doesn't have are rejected when learning.
    bad = cl.EmbeddingPropagator(negative_types="query=shoe", dims=4, passes=1, indicator=False)
    with pytest.raises(ValueError):
        bad.learn_features(graph, cl.FeatureSet.new_from_graph(graph))
