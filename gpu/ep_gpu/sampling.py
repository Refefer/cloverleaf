"""Batched, on-device sampling of features, neighbours and negatives, with cloverleaf's
semantics (src/algos/utils.rs `Sample`, src/algos/ep/model.rs, src/algos/ep/negatives.rs and
src/algos/grad_utils/node_sampler.rs): only the random number streams differ.

Every function takes a 1-D tensor of node ids and returns padded tensors plus a mask (or token
weights, 0 for padding), so a whole batch is handled with a few tensor operations.
"""
import numpy as np
import torch

WALK_STEPS = 10          # the longest random walk, for hard negatives and the PPR loss
HARD_WALK_RESTART = 0.25  # random-walk hard negatives' restart probability


def _ranges(ptr, nodes):
    starts = ptr[nodes]
    return starts, ptr[nodes + 1] - starts


def check_sample(what, value):
    """A sample size as cloverleaf's `Sample::new` reads it: None for everything, a fraction in
    (0, 1) or a count >= 1."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
        raise ValueError(f"{what} must be None, a fraction in (0, 1) or a count >= 1, got {value!r}")
    return float(value) if value < 1 else int(value)


def sample_count(counts, sample, generator=None):
    """How many of each row's `counts` items to keep and the weight scale that goes with it, as
    `Sample::sample(n, at_least_one = true)`:

      None       every item, scale 1
      a count k  min(k, n) items, scale n / min(k, n)
      a fraction a Binomial(n, p) draw, scale 1 / p; a draw of 0 keeps one item, with scale
                 (1 - p^n) / p

    Rows without items keep none.  Returns (keep (B,) int64, scale (B,) float32)."""
    n = counts.long()
    if sample is None:
        return n, torch.ones(len(n), device=n.device)
    if isinstance(sample, float):
        p = sample
        nf = n.float()
        k = torch.binomial(nf, torch.full_like(nf, p), generator=generator).long()
        scale = torch.where(k == 0, (1 - p ** nf) / p, torch.full_like(nf, 1 / p))
        k = torch.minimum(k.clamp(min=1), n)
        return k, scale
    k = n.clamp(max=int(sample))
    return k, n.float() / k.clamp(min=1).float()


def sample_features(graph, nodes, max_features=None, generator=None):
    """Each node's features, or a random subset of them without replacement (sample_count).
    Returns (feature ids, mask), both (len(nodes), L), and each node's weight scale (len(nodes),)."""
    starts, counts = _ranges(graph.feat_ptr, nodes)
    keep, scale = sample_count(counts, max_features, generator)
    width = int(counts.max()) if len(nodes) else 0
    pos = torch.arange(width, device=nodes.device).expand(len(nodes), width)
    valid = pos < counts[:, None]
    if max_features is not None:
        # A random subset: rank the valid positions by random keys and keep the first `keep`.
        keys = torch.rand(len(nodes), width, device=nodes.device, generator=generator)
        keys = keys.masked_fill(~valid, 2.0)
        pos = torch.argsort(keys, dim=1)
    width_kept = int(keep.max()) if len(nodes) else 0
    pos = pos[:, :width_kept]
    mask = torch.arange(width_kept, device=nodes.device)[None, :] < keep[:, None]
    idx = graph.feat_idx[(starts[:, None] + pos).masked_fill(~mask, 0).clamp(max=len(graph.feat_idx) - 1)]
    return idx.masked_fill(~mask, 0), mask, scale


def sample_neighbours(graph, nodes, max_nodes=None, weighted=False, generator=None):
    """Each node's neighbours, or a sample of them without replacement (sample_count): uniform,
    or with `weighted` in proportion to edge weight (the keys u^(1/w) of Efraimidis and
    Spirakis, as cloverleaf's weighted reservoir).

    Returns (neighbour ids, edge weights, mask), each (len(nodes), K), and whether each node's
    neighbours were sampled rather than all taken.
    """
    starts, degree = _ranges(graph.adj_ptr, nodes)
    device = nodes.device
    keep, _ = sample_count(degree, max_nodes, generator)
    sampled_nodes = keep < degree
    width = int(keep.max()) if len(nodes) else 0
    offsets = torch.arange(width, device=device).expand(len(nodes), width).clone()
    mask = offsets < keep[:, None]
    rows = sampled_nodes.nonzero(as_tuple=True)[0]
    if len(rows):
        # Every edge of the sampled nodes gets a key; each node keeps its `keep` largest.
        deg = degree[rows]
        first = torch.cumsum(deg, 0) - deg
        owner = torch.repeat_interleave(torch.arange(len(rows), device=device), deg)
        offset = torch.arange(int(deg.sum()), device=device) - first[owner]
        key = torch.rand(len(owner), device=device, generator=generator)
        if weighted:
            w = graph.adj_w[starts[rows][owner] + offset]
            key = torch.log(key.clamp(min=1e-30)) / w.clamp(min=1e-30)
        by_key = torch.argsort(key, descending=True)
        order = by_key[torch.argsort(owner[by_key], stable=True)]
        rank = torch.arange(len(owner), device=device) - first[owner[order]]
        chosen = rank < keep[rows][owner[order]]
        offsets[rows[owner[order][chosen]], rank[chosen]] = offset[order][chosen]
    pos = (starts[:, None] + offsets).masked_fill(~mask, 0).clamp(max=max(len(graph.adj_idx) - 1, 0))
    nbrs = graph.adj_idx[pos].masked_fill(~mask, 0)
    weights = graph.adj_w[pos].masked_fill(~mask, 0.0)
    return nbrs, weights, mask, sampled_nodes


def sample_negatives(num_nodes, nodes, count, generator=None):
    """`count` uniformly random nodes per anchor, never the anchor itself."""
    shift = torch.randint(1, max(num_nodes, 2), (len(nodes), count), device=nodes.device,
                          generator=generator)
    return (nodes[:, None] + shift) % num_nodes


def parse_negative_types(spec):
    """"query=product;product=product,query" -> {"query": ["product"], "product": ["product",
    "query"]}: for each anchor node type, the node types its negatives may be."""
    mapping = {}
    for part in filter(None, (p.strip() for p in spec.split(";"))):
        anchor, sep, allowed = part.partition("=")
        types = [t.strip() for t in allowed.split(",") if t.strip()]
        if not sep or not anchor.strip() or not types:
            raise ValueError(f"negative_types: expected ANCHOR=TYPE[,TYPE...] separated by ';', got {part!r}")
        if anchor.strip() in mapping:
            raise ValueError(f"negative_types: anchor type {anchor.strip()!r} given twice")
        mapping[anchor.strip()] = types
    if not mapping:
        raise ValueError("negative_types is empty")
    return mapping


class NegativeTypes:
    """Which node types each anchor's negatives may be, from a mapping anchor type -> allowed
    types (parse_negative_types); anchor types it leaves out may draw any node.  A negative is a
    uniformly drawn allowed type, then a uniformly drawn node of that type, so a rare type is
    drawn as often as a common one; a pool is drawn per drawable type in equal shares."""

    def __init__(self, node_types, mapping, device):
        names = sorted(set(node_types))
        index = {n: i for i, n in enumerate(names)}
        for anchor, allowed in mapping.items():
            unknown = [t for t in [anchor, *allowed] if t not in index]
            if unknown:
                raise ValueError(f"negative_types names node types not in the graph: {', '.join(unknown)} "
                                 f"(it has {', '.join(names)})")
        _, ids = np.unique(np.asarray(node_types), return_inverse=True)
        self.num_nodes = len(node_types)
        self.type_of = torch.from_numpy(ids).to(device)
        self.allowed = torch.ones(len(names), len(names), dtype=torch.bool, device=device)
        self.any_type = torch.ones(len(names), dtype=torch.bool, device=device)
        for anchor, allowed in mapping.items():
            self.allowed[index[anchor]] = False
            self.allowed[index[anchor], [index[t] for t in allowed]] = True
            self.any_type[index[anchor]] = False
        used = self.allowed.any(0).nonzero(as_tuple=True)[0].tolist()
        self.members = [(self.type_of == t).nonzero(as_tuple=True)[0] for t in used]
        # Each type's nodes, concatenated, for typed draws.
        counts = torch.bincount(self.type_of, minlength=len(names))
        self.member_nodes = torch.argsort(self.type_of, stable=True)
        self.member_start = torch.cumsum(counts, 0) - counts
        self.member_count = counts
        width = int(self.allowed.sum(1).max())
        self.allowed_types = torch.zeros(len(names), width, dtype=torch.long, device=device)
        self.allowed_count = self.allowed.sum(1)
        for t in range(len(names)):
            ids_t = self.allowed[t].nonzero(as_tuple=True)[0]
            self.allowed_types[t, :len(ids_t)] = ids_t

    def draw(self, nodes, count, generator=None):
        """`count` negatives per anchor: an allowed type uniformly, then one of its nodes
        uniformly; anchors of a type the mapping leaves out draw from every node.  Never the
        anchor itself, unless 64 redraws all return it."""
        device = nodes.device
        anchor_type = self.type_of[nodes]

        def once(shape_like):
            rows = shape_like
            a = anchor_type[rows]
            u = torch.rand(len(rows), 2, device=device, generator=generator)
            t = self.allowed_types[a, (u[:, 0] * self.allowed_count[a]).long().clamp(max=self.allowed_types.shape[1] - 1)]
            typed = self.member_nodes[self.member_start[t] + (u[:, 1] * self.member_count[t]).long()]
            anywhere = (u[:, 1] * self.num_nodes).long().clamp(max=self.num_nodes - 1)
            return torch.where(self.any_type[a], anywhere, typed)

        rows = torch.arange(len(nodes), device=device).repeat_interleave(count)
        out = once(rows)
        for _ in range(64):
            clash = (out == nodes[rows]).nonzero(as_tuple=True)[0]
            if not len(clash):
                break
            out[clash] = once(rows[clash])
        return out.view(len(nodes), count).to(nodes.dtype)

    def pool(self, size, generator=None):
        share = -(-size // len(self.members))
        return torch.cat([m[torch.randint(0, len(m), (share,), device=m.device, generator=generator)]
                          for m in self.members])[:size]

    def allowed_mask(self, nodes, pool):
        """(len(nodes), len(pool)): True where the pool node's type may be the anchor's negative."""
        return self.allowed[self.type_of[nodes]][:, self.type_of[pool]]


def draw_pool(graph, size, device, negative_types=None, generator=None):
    """A batch's pool of candidate nodes, for nearest hard negatives and whole-pool negatives:
    uniform over every node (repeats allowed), or per drawable type in equal shares."""
    if negative_types is not None:
        return negative_types.pool(size, generator)
    return torch.randint(0, graph.num_nodes, (size,), device=device, generator=generator)


def pick_slots(usable, count, generator=None):
    """`count` pool slots per anchor, uniformly and with replacement from those it may use.
    usable: (B, P) bool.  Returns the slots (B, count) and which anchors had any to draw (B,);
    the others' slots are placeholders."""
    drew = usable.any(dim=1)
    weights = (usable | ~drew[:, None]).float()
    return torch.multinomial(weights, count, replacement=True, generator=generator), drew


def random_negatives(graph, nodes, count, negative_types=None, generator=None):
    """`count` random negatives per anchor, (len(nodes), count): uniform over the other nodes, or
    by type with negative_types."""
    if negative_types is not None:
        return negative_types.draw(nodes, count, generator)
    return sample_negatives(graph.num_nodes, nodes, count, generator)


def _walk(graph, anchors, restart_p, generator):
    """One random walk per entry of `anchors` (any shape), following edges uniformly for up to
    WALK_STEPS steps; after each step but the first it stops with probability restart_p unless
    it is back on its anchor.  Returns where each walk ended."""
    node = anchors.clone()
    active = torch.ones_like(node, dtype=torch.bool)
    for i in range(1, WALK_STEPS + 1):
        start, degree = _ranges(graph.adj_ptr, node)
        active = active & (degree > 0)
        u = torch.rand(node.shape, device=node.device, generator=generator)
        step = graph.adj_idx[(start + (u * degree).long().clamp(max=(degree - 1).clamp(min=0)))
                             .clamp(max=max(len(graph.adj_idx) - 1, 0))].to(node.dtype)
        node = torch.where(active, step, node)
        if i > 1:
            stop = torch.rand(node.shape, device=node.device, generator=generator) < restart_p
            active = active & ~(stop & (node != anchors))
    return node


def walk_negatives(graph, keys, nodes, count, hard, generator=None):
    """`count` negatives per anchor, up to min(hard, count) of them found by random walks from
    the anchor (distinct nodes that aren't the anchor or its neighbours, from at most twice that
    many walks) and the rest uniform, as cloverleaf's RandomWalkHardSampler.  keys:
    edge_keys(graph)."""
    out = sample_negatives(graph.num_nodes, nodes, count, generator)
    hard = min(hard, count)
    if hard == 0:
        return out
    ends = _walk(graph, nodes[:, None].expand(-1, 2 * hard), HARD_WALK_RESTART, generator)
    ok = (ends != nodes[:, None]) & ~are_neighbours(keys, graph.num_nodes, nodes, ends)
    found = torch.zeros(len(nodes), dtype=torch.long, device=nodes.device)
    rows = torch.arange(len(nodes), device=nodes.device)
    for j in range(2 * hard):
        slot = torch.arange(hard, device=nodes.device)[None, :] < found[:, None]
        seen = ((out[:, :hard] == ends[:, j:j + 1]) & slot).any(1)
        take = ok[:, j] & ~seen & (found < hard)
        out[rows[take], found[take]] = ends[take, j]
        found = found + take
    return out


def walk_positives(graph, nodes, count, restart_p, generator=None):
    """The PPR loss's positives: `count` random walks per anchor (cloverleaf's loss.rs
    random_walk).  A walk that ends on its anchor gives one of the anchor's neighbours instead;
    an anchor without edges gives itself, once.  Returns (node ids, mask), both
    (len(nodes), count)."""
    ends = _walk(graph, nodes[:, None].expand(-1, count), restart_p, generator)
    start, degree = _ranges(graph.adj_ptr, nodes)
    u = torch.rand(ends.shape, device=nodes.device, generator=generator)
    pos = (start[:, None] + (u * degree[:, None]).long().clamp(max=(degree - 1).clamp(min=0)[:, None]))
    neighbour = graph.adj_idx[pos.clamp(max=max(len(graph.adj_idx) - 1, 0))].to(nodes.dtype)
    ends = torch.where(ends == nodes[:, None], neighbour, ends)
    isolated = degree == 0
    ends = torch.where(isolated[:, None], nodes[:, None].expand_as(ends), ends)
    mask = torch.ones_like(ends, dtype=torch.bool)
    mask[isolated, 1:] = False
    return ends, mask


def node_set_features(graph, node_ids, node_weights, max_features=None, generator=None):
    """Each of a (B, K) set of nodes' own features, one row per node, and each node's weight
    (0 for padding).  Returns (feature ids, feature mask), both (B * K, L), the weights (B, K)
    and each node's feature-sampling scale (B, K)."""
    fidx, fmask, scale = sample_features(graph, node_ids.reshape(-1), max_features, generator)
    fmask = fmask & (node_weights.reshape(-1, 1) > 0)
    return fidx.masked_fill(~fmask, 0), fmask, node_weights, scale.view(node_weights.shape)


def flatten_tokens(fidx, fmask, weights, scale):
    """node_set_features' rows as one token set per anchor, with a weight per token (0 for
    padding): the node's weight times its feature-sampling scale, so a node counts in
    proportion to all its features however many were sampled, as in cloverleaf, where a
    feature shared by several nodes counts once per node.  Returns (feature ids, token
    weights), both (B, K * L)."""
    b, k = weights.shape
    l = fidx.shape[1]
    tok_w = ((weights * scale).reshape(-1, 1) * fmask).reshape(b, k * l)
    return fidx.reshape(b, k * l), tok_w


def neighbour_weights(graph, nodes, max_nodes=None, weighted_sampling=False, weighted_averaging=False,
                      generator=None):
    """A sample of each node's neighbours and each one's weight in the reconstruction (0 for
    padding): its edge weight with weighted_averaging, 1 otherwise.  As in cloverleaf, edge
    weights aren't applied again to neighbours already sampled in proportion to them.  Returns
    (neighbour ids, weights), both (len(nodes), K)."""
    nbrs, edge_w, nmask, sampled = sample_neighbours(graph, nodes, max_nodes, weighted_sampling, generator)
    w = nmask.float()
    if weighted_averaging:
        use_edge_w = ~sampled if weighted_sampling else torch.ones_like(sampled)
        w = torch.where(use_edge_w[:, None], edge_w, w)
    return nbrs, w * nmask


def edge_keys(graph):
    """Every edge as one sorted int64 key, source * N + target, for `are_neighbours`."""
    n = graph.num_nodes
    src = torch.repeat_interleave(torch.arange(n, device=graph.adj_ptr.device), graph.degrees())
    return torch.sort(src * n + graph.adj_idx.long()).values


def are_neighbours(keys, num_nodes, a, b):
    """Whether each b[i, j] is a neighbour of a[i] (a (B,), b (B, K)), from `edge_keys`."""
    query = (a.long()[:, None] * num_nodes + b.long()).reshape(-1)
    pos = torch.searchsorted(keys, query).clamp(max=max(len(keys) - 1, 0))
    return (keys[pos] == query).reshape(b.shape) if len(keys) else torch.zeros(b.shape, dtype=torch.bool, device=b.device)
