import pytest
import torch

from ep_gpu import data, sampling


@pytest.fixture
def tiny(tmp_path):
    """a - b - c - a triangle plus c - d; d has no features."""
    edges = tmp_path / "g.edges"
    edges.write_text("n\ta\tn\tb\t1\n"
                     "n\tb\tn\tc\t1\n"
                     "n\tc\tn\ta\t3\n"
                     "n\tc\tm\td\t1\n")
    feats = tmp_path / "g.features"
    feats.write_text("n\ta\tx y\n"
                     "n\tb\ty z w\n"
                     "n\tc\tx\n"
                     "n\tzz\tq\n")   # not in the graph: ignored
    return str(edges), str(feats)


def neighbours(g, v):
    return set(g.adj_idx[g.adj_ptr[v]:g.adj_ptr[v + 1]].tolist())


def features(g, v):
    return {g.feature_keys[f] for f in g.feat_idx[g.feat_ptr[v]:g.feat_ptr[v + 1]].tolist()}


def test_nodes_are_numbered_in_order_of_appearance(tiny):
    g = data.load(*tiny)
    assert list(zip(g.node_types, g.node_names)) == [("n", "a"), ("n", "b"), ("n", "c"), ("m", "d")]


def test_undirected_adjacency(tiny):
    g = data.load(*tiny)
    assert neighbours(g, 0) == {1, 2}
    assert neighbours(g, 2) == {0, 1, 3}
    assert neighbours(g, 3) == {2}


def test_directed_adjacency(tiny):
    g = data.load(*tiny, directed=True)
    assert neighbours(g, 0) == {1}
    assert neighbours(g, 3) == set()


def test_features_are_namespaced_by_node_type_and_missing_nodes_get_their_own(tiny):
    g = data.load(*tiny)
    assert features(g, 0) == {("n", "x"), ("n", "y")}
    assert features(g, 3) == {("node", "3")}
    assert ("n", "q") not in g.feature_keys


def test_single_namespace(tiny):
    g = data.load(*tiny, namespace="feat")
    assert features(g, 1) == {("feat", "y"), ("feat", "z"), ("feat", "w")}


def test_sample_all_features(tiny):
    g = data.load(*tiny)
    idx, mask, scale = sampling.sample_features(g, torch.tensor([0, 1, 2, 3]))
    assert scale.tolist() == [1.0] * 4
    for row, v in enumerate([0, 1, 2, 3]):
        got = {g.feature_keys[f] for f in idx[row][mask[row]].tolist()}
        assert got == features(g, v)


@pytest.mark.parametrize("max_features,expected", [(0.5, None), (2, [2, 2, 1, 1]), (1, [1, 1, 1, 1])])
def test_sample_feature_subsets(tiny, max_features, expected):
    g = data.load(*tiny)
    nodes = torch.tensor([0, 1, 2, 3])
    for seed in range(20):
        gen = torch.Generator().manual_seed(seed)
        idx, mask, _ = sampling.sample_features(g, nodes, max_features, gen)
        kept = mask.sum(dim=1).tolist()
        if expected is None:   # a fraction: a binomial count, at least one
            assert all(1 <= k <= n for k, n in zip(kept, [2, 3, 1, 1]))
        else:
            assert kept == expected
        for row, v in enumerate(nodes.tolist()):
            sampled = [g.feature_keys[f] for f in idx[row][mask[row]].tolist()]
            assert len(set(sampled)) == len(sampled), "sampled without replacement"
            assert set(sampled) <= features(g, v)


def test_sample_all_neighbours(tiny):
    g = data.load(*tiny)
    nbrs, w, mask, sampled = sampling.sample_neighbours(g, torch.tensor([0, 2, 3]))
    assert set(nbrs[1][mask[1]].tolist()) == {0, 1, 3}
    assert set(nbrs[2][mask[2]].tolist()) == {2}
    assert not sampled.any()
    # Weights are each node's transition probabilities: a's edges have weights 1 (b) and 3 (c).
    assert dict(zip(nbrs[0][mask[0]].tolist(), w[0][mask[0]].tolist())) == {1: 0.25, 2: 0.75}


def test_sampled_neighbours_are_real_neighbours(tiny):
    g = data.load(*tiny)
    nodes = torch.tensor([0, 1, 2, 3])
    for seed in range(20):
        nbrs, _, mask, sampled = sampling.sample_neighbours(g, nodes, max_nodes=2,
                                                            generator=torch.Generator().manual_seed(seed))
        for row, v in enumerate(nodes.tolist()):
            assert set(nbrs[row][mask[row]].tolist()) <= neighbours(g, v)
            picked = nbrs[row][mask[row]].tolist()
            assert len(set(picked)) == len(picked), "sampled without replacement"
        # Only c has more than 2 neighbours, so only c is sampled; the rest take all of theirs.
        assert sampled.tolist() == [False, False, True, False]
        assert mask.sum(dim=1).tolist() == [2, 2, 2, 1]


def test_weighted_sampling_follows_edge_weights(tmp_path):
    path = tmp_path / "star.edges"
    path.write_text("n\thub\tn\tx\t1\nn\thub\tn\ty\t3\nn\thub\tn\tz\t0.0001\n")
    g = data.load(str(path))
    hub = torch.zeros(20000, dtype=torch.long)
    nbrs, _, mask, _ = sampling.sample_neighbours(g, hub, max_nodes=1, weighted=True,
                                                  generator=torch.Generator().manual_seed(0))
    picked = nbrs[mask]
    share_y = (picked == g.node_id("n", "y")).float().mean().item()
    assert abs(share_y - 0.75) < 0.02, share_y


def test_negatives_are_never_the_anchor():
    nodes = torch.arange(5).repeat(200)
    neg = sampling.sample_negatives(5, nodes, 3, torch.Generator().manual_seed(0))
    assert (neg != nodes[:, None]).all()
    assert neg.min() >= 0 and neg.max() < 5
    assert set(neg.flatten().tolist()) == set(range(5))


def flat_tokens(g, nodes, max_nodes=None, max_features=None, weighted_sampling=False,
                weighted_averaging=False, generator=None):
    """h~(v)'s token set as the trainer builds it for mean pooling."""
    around, w = sampling.neighbour_weights(g, nodes, max_nodes, weighted_sampling, weighted_averaging, generator)
    fidx, fmask, w, scale = sampling.node_set_features(g, around, w, max_features, generator)
    return sampling.flatten_tokens(fidx, fmask, w, scale)


def token_weights(g, idx, w):
    counts = {}
    for f, wt in zip(idx.tolist(), w.tolist()):
        if wt > 0:
            counts[g.feature_keys[f]] = counts.get(g.feature_keys[f], 0) + wt
    return counts


def test_flat_tokens_count_each_neighbours_features(tiny):
    g = data.load(*tiny)
    idx, w = flat_tokens(g, torch.tensor([2]))
    # c's neighbours a (x, y), b (y, z, w) and d (node 3): y counts twice.
    assert token_weights(g, idx[0], w[0]) == {("n", "x"): 1, ("n", "y"): 2, ("n", "z"): 1, ("n", "w"): 1,
                                              ("node", "3"): 1}


def test_weighted_averaging_uses_edge_weights(tiny):
    g = data.load(*tiny)
    idx, w = flat_tokens(g, torch.tensor([0]), weighted_averaging=True)
    # a's neighbours: b (weight 1), c (weight 3), so b's features weigh a third of c's.
    assert token_weights(g, idx[0], w[0]) == pytest.approx(
        {("n", "y"): 0.25, ("n", "z"): 0.25, ("n", "w"): 0.25, ("n", "x"): 0.75})


def test_flat_tokens_scale_sampled_features_to_the_nodes_full_count(tiny):
    """A neighbour whose features were sampled still counts in proportion to all of them: b has
    three features, so one sampled feature weighs 3 (cloverleaf's dropout correction)."""
    g = data.load(*tiny)
    for seed in range(10):
        idx, w = flat_tokens(g, torch.tensor([0]), max_features=1, generator=torch.Generator().manual_seed(seed))
        weights = token_weights(g, idx[0], w[0])
        assert weights[("n", "x")] == 1.0                      # c's only feature
        (b_feature, b_weight), = [(k, v) for k, v in weights.items() if k != ("n", "x")]
        assert b_feature in features(g, 1) and b_weight == 3.0


def test_load_cached_reuses_the_parsed_graph(tiny, tmp_path):
    cache = str(tmp_path / "g.cache")
    first = data.load_cached(cache, *tiny)
    again = data.load_cached(cache, *tiny)
    assert again.node_names == first.node_names
    assert torch.equal(again.adj_idx, first.adj_idx) and torch.equal(again.feat_idx, first.feat_idx)
    # A different namespace isn't served from the cache.
    other = data.load_cached(cache, *tiny, namespace="feat")
    assert other.feature_keys != first.feature_keys


def test_node_set_features_one_row_per_neighbour(tiny):
    g = data.load(*tiny)
    around, w = sampling.neighbour_weights(g, torch.tensor([0, 3]))
    fidx, fmask, w, _ = sampling.node_set_features(g, around, w)
    k = w.shape[1]
    # a's neighbours b and c; d's only neighbour is c, so its second slot is padding.
    rows_a = [{g.feature_keys[f] for f in fidx[i][fmask[i]].tolist()} for i in range(k)]
    assert sorted(map(sorted, rows_a)) == sorted(map(sorted, [features(g, 1), features(g, 2)]))
    assert w[1].tolist() == [1.0, 0.0]
    assert not fmask[k + 1].any(), "a padded neighbour contributes no features"


def test_ids_are_int32_and_offsets_int64(tiny):
    g = data.load(*tiny)
    assert g.adj_idx.dtype == torch.int32 and g.feat_idx.dtype == torch.int32
    assert g.adj_ptr.dtype == torch.int64 and g.feat_ptr.dtype == torch.int64


def test_prune_min_count_drops_rare_features_and_fills_emptied_nodes(tmp_path):
    edges = tmp_path / "g.edges"
    edges.write_text("n\ta\tn\tb\t1\nn\tb\tn\tc\t1\nn\tc\tn\td\t1\n")
    feats = tmp_path / "g.features"
    feats.write_text("n\ta\tx y\nn\tb\ty z\nn\tc\tx w\nn\td\tq\n")
    g = data.load(str(edges), str(feats), prune_min_count=2)
    by_node = {g.node_names[v]: {g.feature_keys[f] for f in
                                 g.feat_idx[int(g.feat_ptr[v]):int(g.feat_ptr[v + 1])].tolist()}
               for v in range(g.num_nodes)}
    assert by_node == {"a": {("n", "x"), ("n", "y")}, "b": {("n", "y")}, "c": {("n", "x")},
                       "d": {("node", "3")}}
    assert len(g.feature_keys) == 3
    assert data.load(str(edges), str(feats), prune_min_count=1).num_features == 5   # 0 and 1 keep all


@pytest.mark.parametrize("bad", [-1, 1.5, True])
def test_prune_min_count_rejects_bad_values(tmp_path, bad):
    edges = tmp_path / "g.edges"
    edges.write_text("n\ta\tn\tb\t1\n")
    with pytest.raises(ValueError):
        data.load(str(edges), prune_min_count=bad)


def test_graph_cache_rebuilds_when_pruning_changes(tmp_path):
    edges = tmp_path / "g.edges"
    edges.write_text("n\ta\tn\tb\t1\n")
    feats = tmp_path / "g.features"
    feats.write_text("n\ta\tx\nn\tb\tx y\n")
    cache = str(tmp_path / "g.pt")
    assert data.load_cached(cache, str(edges), str(feats)).num_features == 2
    assert data.load_cached(cache, str(edges), str(feats), prune_min_count=2).num_features == 1


def test_shared_namespace_gives_each_token_a_shared_feature_and_a_zeroed_offset(tmp_path):
    edges = tmp_path / "g.edges"
    edges.write_text("q\ta\tp\tb\t1\nq\ta\tp\tc\t1\n")
    feats = tmp_path / "g.features"
    feats.write_text("q\ta\tx y\np\tb\tx z\n")
    g = data.load(str(edges), str(feats), shared_namespace="feat")
    assert features(g, g.node_id("q", "a")) == {("q", "x"), ("q", "y"), ("feat", "x"), ("feat", "y")}
    assert features(g, g.node_id("p", "b")) == {("p", "x"), ("p", "z"), ("feat", "x"), ("feat", "z")}
    assert features(g, g.node_id("p", "c")) == {("node", "2")}
    zeroed = {g.feature_keys[i] for i in g.zero_init.tolist()}
    assert zeroed == {("q", "x"), ("q", "y"), ("p", "x"), ("p", "z")}   # not the shared ones or ("node", "2")
    assert data.load(str(edges), str(feats)).zero_init is None


def test_shared_namespace_prunes_shared_and_offset_features_separately(tmp_path):
    edges = tmp_path / "g.edges"
    edges.write_text("q\ta\tp\tb\t1\n")
    feats = tmp_path / "g.features"
    feats.write_text("q\ta\tx\np\tb\tx\n")
    g = data.load(str(edges), str(feats), prune_min_count=2, shared_namespace="feat")
    assert g.feature_keys == [("feat", "x")] and g.zero_init.tolist() == []


@pytest.mark.parametrize("namespace,shared", [("one", "feat"), ("node_type", "q"), ("node_type", "node")])
def test_shared_namespace_rejects_conflicting_settings(tmp_path, namespace, shared):
    edges = tmp_path / "g.edges"
    edges.write_text("q\ta\tp\tb\t1\n")
    feats = tmp_path / "g.features"
    feats.write_text("q\ta\tx\n")
    with pytest.raises(ValueError):
        data.load(str(edges), str(feats), namespace=namespace, shared_namespace=shared)


def test_graph_cache_rebuilds_when_shared_namespace_changes(tmp_path):
    edges = tmp_path / "g.edges"
    edges.write_text("n\ta\tn\tb\t1\n")
    feats = tmp_path / "g.features"
    feats.write_text("n\ta\tx\nn\tb\tx y\n")
    cache = str(tmp_path / "g.pt")
    assert data.load_cached(cache, str(edges), str(feats)).num_features == 2
    assert data.load_cached(cache, str(edges), str(feats), shared_namespace="feat").num_features == 4


# Sample sizes, as cloverleaf's Sample::sample(n, at_least_one = true).

def test_sample_count_all_and_fixed():
    counts = torch.tensor([0, 1, 3, 10])
    keep, scale = sampling.sample_count(counts, None)
    assert keep.tolist() == [0, 1, 3, 10] and scale.tolist() == [1.0] * 4
    keep, scale = sampling.sample_count(counts, 4)
    assert keep.tolist() == [0, 1, 3, 4]
    assert scale[1:].tolist() == [1.0, 1.0, 2.5]           # n / min(k, n)


def test_sample_count_fraction_is_binomial_with_at_least_one():
    p, n = 0.3, 6
    counts = torch.full((40000,), n)
    keep, scale = sampling.sample_count(counts, p, torch.Generator().manual_seed(0))
    assert keep.min() == 1 and keep.max() <= n
    # A draw of 0 (probability 0.7^6) keeps one item with scale (1 - p^n) / p; the rest 1 / p.
    zero = (1 - p ** n) / p
    is_zero = torch.isclose(scale, torch.tensor(zero))
    assert torch.isclose(scale[~is_zero], torch.tensor(1 / p)).all()
    assert abs(is_zero.float().mean().item() - 0.7 ** 6) < 0.01
    assert (keep[is_zero] == 1).all()
    assert abs(keep[~is_zero].float().mean().item() - n * p / (1 - 0.7 ** 6)) < 0.03
    # Rows without items keep none.
    assert sampling.sample_count(torch.tensor([0, 0]), p, torch.Generator().manual_seed(0))[0].tolist() == [0, 0]


@pytest.mark.parametrize("bad", [0, -1, True, "3"])
def test_check_sample_rejects(bad):
    with pytest.raises(ValueError):
        sampling.check_sample("max_nodes", bad)


def test_check_sample_reads_fractions_and_counts():
    assert sampling.check_sample("x", None) is None
    assert sampling.check_sample("x", 0.5) == 0.5 and isinstance(sampling.check_sample("x", 0.5), float)
    assert sampling.check_sample("x", 3.0) == 3 and isinstance(sampling.check_sample("x", 3.0), int)


def star(tmp_path, weights):
    path = tmp_path / "star.edges"
    path.write_text("".join(f"n\thub\tn\tx{i}\t{w}\n" for i, w in enumerate(weights)))
    return data.load(str(path))


def test_neighbours_are_sampled_without_replacement(tmp_path):
    g = star(tmp_path, [1] * 9)
    hub = torch.zeros(500, dtype=torch.long)
    for weighted in (False, True):
        nbrs, _, mask, sampled = sampling.sample_neighbours(g, hub, max_nodes=4, weighted=weighted,
                                                            generator=torch.Generator().manual_seed(0))
        assert mask.all() and sampled.all() and nbrs.shape == (500, 4)
        assert (nbrs.sort(1).values.diff(dim=1) != 0).all(), "no neighbour twice"
        # Uniform over the 9 neighbours.
        share = torch.bincount(nbrs.flatten().long(), minlength=10)[1:].float() / nbrs.numel()
        assert (share - 1 / 9).abs().max() < 0.03, share


def test_neighbours_all_taken_when_degree_is_within_the_count(tmp_path):
    g = star(tmp_path, [1, 2, 3])
    nbrs, _, mask, sampled = sampling.sample_neighbours(g, torch.tensor([0, 1]), max_nodes=3,
                                                        generator=torch.Generator().manual_seed(0))
    assert not sampled.any()
    assert set(nbrs[0][mask[0]].tolist()) == {1, 2, 3} and nbrs[1][mask[1]].tolist() == [0]


def test_weighted_neighbour_sampling_favours_heavy_edges(tmp_path):
    """Weights 98 / 1 / 1, one neighbour: the heavy one 98% of the time (a third if uniform)."""
    g = star(tmp_path, [98, 1, 1])
    hub = torch.zeros(4000, dtype=torch.long)
    nbrs, _, _, _ = sampling.sample_neighbours(g, hub, max_nodes=1, weighted=True,
                                               generator=torch.Generator().manual_seed(0))
    assert (nbrs == 1).float().mean().item() > 0.95
    # Two of three without replacement: the heavy one is nearly always among them.
    nbrs, _, _, _ = sampling.sample_neighbours(g, hub, max_nodes=2, weighted=True,
                                               generator=torch.Generator().manual_seed(1))
    assert (nbrs == 1).any(1).float().mean().item() > 0.99


def test_weighted_sample_is_averaged_uniformly_and_a_full_neighbourhood_by_edge_weight(tmp_path):
    g = star(tmp_path, [98, 1, 1])
    hub = torch.tensor([0])
    _, w = sampling.neighbour_weights(g, hub, 2, weighted_sampling=True, weighted_averaging=True,
                                      generator=torch.Generator().manual_seed(0))
    assert w.tolist() == [[1.0, 1.0]]                       # not weighted twice
    nbrs, w = sampling.neighbour_weights(g, hub, None, weighted_sampling=True, weighted_averaging=True)
    by_node = dict(zip(nbrs[0].tolist(), w[0].tolist()))
    assert by_node[1] / by_node[2] == pytest.approx(98, rel=1e-3) and by_node[2] == pytest.approx(by_node[3])
    # A uniform sample applies the edge weights itself.
    nbrs, w = sampling.neighbour_weights(g, hub, 2, weighted_sampling=False, weighted_averaging=True,
                                         generator=torch.Generator().manual_seed(0))
    for node, weight in zip(nbrs[0].tolist(), w[0].tolist()):
        assert weight == pytest.approx(0.98 if node == 1 else 0.01)


def test_fraction_of_neighbours_keeps_at_least_one(tmp_path):
    g = star(tmp_path, [1] * 6)
    nodes = torch.tensor([0, 1, 2] * 200)
    nbrs, _, mask, _ = sampling.sample_neighbours(g, nodes, max_nodes=0.3, generator=torch.Generator().manual_seed(0))
    kept = mask.sum(1)
    assert kept.min() == 1 and (kept[nodes != 0] == 1).all() and kept[nodes == 0].max() > 1


# Random walks.

@pytest.fixture
def path_graph(tmp_path):
    """a - b - c - d - e in a line, and an isolated pair f - g."""
    edges = tmp_path / "p.edges"
    edges.write_text("n\ta\tn\tb\t1\nn\tb\tn\tc\t1\nn\tc\tn\td\t1\nn\td\tn\te\t1\nn\tf\tn\tg\t1\n")
    return data.load(str(edges))


def test_walk_negatives_are_never_the_anchor_or_its_neighbours(path_graph):
    g = path_graph
    keys = sampling.edge_keys(g)
    nodes = torch.arange(g.num_nodes).repeat(300)
    neg = sampling.walk_negatives(g, keys, nodes, 3, 2, torch.Generator().manual_seed(0))
    assert neg.shape == (len(nodes), 3) and (neg != nodes[:, None]).all()
    # The walk slots (the first two, when walks found any) hold nodes of the anchor's component
    # that aren't its neighbours; for f and g no such node exists, so every slot is uniform.
    a = nodes == 0
    reached = set(neg[a][:, :2].flatten().tolist())
    assert {2, 3} <= reached, "nodes two and three steps from a are found by walks"
    share_far = torch.isin(neg[a][:, 0], torch.tensor([2, 3, 4])).float().mean().item()
    assert share_far > 0.75, share_far                      # uniform would give 3 / 6


def test_walk_negatives_are_distinct(tmp_path):
    """On a - b - c, a's walks can only find c, and only once: the second slot is uniform."""
    edges = tmp_path / "p.edges"
    edges.write_text("n\ta\tn\tb\t1\nn\tb\tn\tc\t1\n")
    g = data.load(str(edges))
    nodes = torch.zeros(2000, dtype=torch.long)
    neg = sampling.walk_negatives(g, sampling.edge_keys(g), nodes, 2, 2, torch.Generator().manual_seed(0))
    assert (neg[:, 0] == 2).float().mean().item() > 0.9
    found = neg[:, 0] == 2
    assert abs((neg[found][:, 1] == 2).float().mean().item() - 0.5) < 0.05


def test_walk_negatives_without_walks_are_uniform(path_graph):
    g = path_graph
    nodes = torch.arange(g.num_nodes).repeat(50)
    neg = sampling.walk_negatives(g, sampling.edge_keys(g), nodes, 2, 0, torch.Generator().manual_seed(0))
    assert (neg != nodes[:, None]).all() and set(neg.flatten().tolist()) == set(range(g.num_nodes))


def test_walk_positives(tmp_path):
    edges = tmp_path / "w.edges"
    edges.write_text("n\ta\tn\tb\t1\nn\tb\tn\tc\t1\n")
    feats = tmp_path / "w.features"
    feats.write_text("n\ta\tx\nn\tb\ty\nn\tc\tz\n")
    g = data.load(str(edges), str(feats))
    nodes = torch.arange(3).repeat(200)
    ends, mask = sampling.walk_positives(g, nodes, 4, 0.5, torch.Generator().manual_seed(0))
    assert mask.all() and (ends != nodes[:, None]).all(), "a walk back on its anchor gives a neighbour"
    assert set(ends[nodes == 0].flatten().tolist()) == {1, 2}


def test_walk_positives_of_an_isolated_node_are_itself_once(tmp_path):
    edges = tmp_path / "w.edges"
    edges.write_text("n\ta\tn\tb\t1\n")
    g = data.load(str(edges), directed=True)                # b has no out-edges
    ends, mask = sampling.walk_positives(g, torch.tensor([1, 0]), 3, 0.5, torch.Generator().manual_seed(0))
    assert ends[0].tolist() == [1, 1, 1] and mask[0].tolist() == [True, False, False]
    assert ends[1].tolist() == [1, 1, 1] and mask[1].all()
