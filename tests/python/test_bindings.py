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
    # Two-step walks from 0 end on 0 (left out) or 2; from 2, on 0 or 4 (and 2).
    two = cl.NeighborhoodAligner(alpha=0.0, sampler=cl.NeighborhoodSampler.ppr(2, walks=4000, seed=3)).align(embs, g)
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


@pytest.mark.parametrize("optimizer", [None, cl.Optimizer.adam(), cl.Optimizer.adamw(0.1)])
def test_embedding_propagator_accepts_optimizer(graph, optimizer):
    ep = cl.EmbeddingPropagator(dims=4, passes=2, valid_pct=0.0, indicator=False,
                                optimizer=optimizer)
    feats = ep.learn_features(graph, cl.FeatureSet.new_from_graph(graph))
    assert feats.dims() == 4


@pytest.mark.parametrize("optimizer", [None, cl.Optimizer.adamw(0.1)])
def test_ppr_rank_accepts_optimizer(graph, optimizer):
    learner = cl.PprRankLearner(0.1, 2, 4, 2, 3.0, 2, 2, 1, valid_pct=0.0,
                                optimizer=optimizer)
    feats = learner.learn_features(graph, cl.FeatureSet.new_from_graph(graph), indicator=False)
    assert feats.dims() == 4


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


@pytest.mark.parametrize("loss", [lambda: cl.PprRankLoss.listnet(), lambda: cl.PprRankLoss.listnet(passive=False),
                                  lambda: cl.PprRankLoss.listmle(), lambda: cl.PprRankLoss.approxndcg(),
                                  lambda: cl.PprRankLoss.approxndcg(0.5), lambda: cl.PprRankLoss.lambdarank(),
                                  lambda: cl.PprRankLoss.lambdarank(temperature=0.5)])
def test_ppr_rank_learns_with_each_loss(graph, loss):
    learner = cl.PprRankLearner(0.1, 2, 4, 2, 3.0, 2, 2, 1, valid_pct=0.0, loss=loss(), weight_decay=0.01)
    feats = learner.learn_features(graph, cl.FeatureSet.new_from_graph(graph), indicator=False)
    assert feats.dims() == 4


def test_ppr_rank_loss_checks_its_settings():
    assert repr(cl.PprRankLoss.lambdarank(0.5)) == "PprRankLoss.lambdarank(temperature=0.5)"
    assert repr(cl.PprRankLoss.listnet()) == "PprRankLoss.listnet(passive=True)"
    for bad in [lambda: cl.PprRankLoss.lambdarank(0.0), lambda: cl.PprRankLoss.approxndcg(-1.0),
                lambda: cl.PprRankLoss.lambdarank(float("nan"))]:
        with pytest.raises(ValueError):
            bad()
    # The loss is a PprRankLoss, which carries its own settings: no names, no separate temperature.
    for bad in [dict(loss="listnet"), dict(loss=3), dict(loss=cl.PprRankLoss.approxndcg(), temperature=0.5)]:
        with pytest.raises(TypeError):
            cl.PprRankLearner(0.1, 2, 4, 2, 3.0, 2, 2, 1, **bad)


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
    assert len(ep.learn_features(graph, features)) == 16
    # Types the graph doesn't have are rejected when learning.
    bad = cl.EmbeddingPropagator(negative_types="query=shoe", dims=4, passes=1, indicator=False)
    with pytest.raises(ValueError):
        bad.learn_features(graph, cl.FeatureSet.new_from_graph(graph))
