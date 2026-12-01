"""EP's losses, batched, with cloverleaf's semantics (src/algos/ep/loss.rs).

Each takes t = h~(v) (B, d), h = h(v) (B, d) and hu = h(u) for the negatives (B, n, d), and returns
one loss per node (B,).  Margin and StarSpace average only their non-zero per-negative terms, and
are 0 when all are zero, as cloverleaf does.

`space` (geometry.py) says how embeddings compare: in Euclidean space, by cosine similarity, and
by Euclidean distance for the margin loss, as cloverleaf does; in the Poincaré ball, by negative
hyperbolic distance, and by that distance for the margin loss.  The embeddings passed in are
already in that space (space.to_space).
"""
import torch

from .geometry import EUCLIDEAN


def _mean_of_positive(terms):
    positive = terms > 0
    count = positive.sum(dim=1)
    return torch.where(count > 0, (terms * positive).sum(dim=1) / count.clamp(min=1),
                       torch.zeros_like(count, dtype=terms.dtype))


def _terms(terms, valid):
    return terms if valid is None else terms.masked_fill(~valid, 0.0)


def margin(t, h, hu, gamma, space=EUCLIDEAN, valid=None):
    """max(0, gamma + d(t, h) - d(t, hu_i)), with the space's distance.  valid: (B, n), False
    for negative slots that are padding."""
    d_pos = space.distance(t, h)
    d_neg = space.distance(t[:, None, :], hu)
    return _mean_of_positive(_terms(torch.relu(gamma + d_pos[:, None] - d_neg), valid))


def starspace(t, h, hu, gamma, space=EUCLIDEAN, valid=None):
    """max(0, gamma - (s(t, h) - s(h, hu_i))), s the space's similarity (cosine in Euclidean
    space, negative distance in the Poincaré ball)."""
    pos = space.similarity(t, h)
    neg = space.similarity(hu, h[:, None, :])
    return _mean_of_positive(_terms(torch.relu(gamma - (pos[:, None] - neg)), valid))


def rank(t, h, hu, tau, space=EUCLIDEAN):
    """-log p(positive) under a softmax over [h.hu_1, ..., h.hu_n, h.t], when p < tau.  Dot
    products, so Euclidean space only."""
    if space is not EUCLIDEAN:
        raise ValueError("the rank loss scores by dot product, so it needs Euclidean space")
    logits = torch.cat([(hu * h[:, None, :]).sum(-1), (h * t).sum(-1, keepdim=True)], dim=1)
    log_p = torch.log_softmax(logits, dim=1)[:, -1]
    return torch.where(log_p.exp() < tau, -log_p, torch.zeros_like(log_p))


def rankspace(t, h, hu, gamma, space=EUCLIDEAN):
    return starspace(t, h, hu, gamma, space) + rank(t, h, hu, gamma, space)


def contrastive(t, h, hu, positive_margin, negative_margin, space=EUCLIDEAN):
    """The mean of the non-zero terms among max(0, positive_margin - cos(t, h)) and each
    max(0, cos(h, hu_i) - negative_margin).  Cosine, so Euclidean space only."""
    if space is not EUCLIDEAN:
        raise ValueError("the contrastive loss scores by cosine, so it needs Euclidean space")
    pos = torch.relu(positive_margin - space.similarity(t, h))
    neg = torch.relu(space.similarity(hu, h[:, None, :]) - negative_margin)
    return _mean_of_positive(torch.cat([neg, pos[:, None]], dim=1))


def infonce(pos, neg, temperature, exclude=None):
    """-log p(positive) under a softmax over [pos, neg_1, ..., neg_K] / temperature, from the
    space's similarities s(h, t) (B,) and s(h, negatives) (B, K); negatives where `exclude`
    (B, K) is True don't count."""
    if exclude is not None:
        neg = neg.masked_fill(exclude, float("-inf"))
    return -torch.log_softmax(torch.cat([pos[:, None], neg], dim=1) / temperature, dim=1)[:, 0]


# Listwise losses over each node's PPR list (ppr.py).  Unlike the losses above there's no
# reconstruction: h(v) is scored against its listed nodes' own embeddings, as retrieval scores
# them, with logits s(h(v), h(u)) / temperature (s the space's similarity), the same for every
# objective.  pos_w (B, k) are the list's weights, 0 for padding; the negatives' logits (B, n) have
# MASKED where a negative must not count.

MASKED = -1e4   # finite, so logcumsumexp's backward pass stays finite


def logits(h, others, temperature, space=EUCLIDEAN):
    """(B, d) against (B, n, d) -> (B, n)."""
    return space.similarity(others, h[:, None, :]) / temperature


def pool_logits(h, pool, temperature, space=EUCLIDEAN):
    """(B, d) against a shared (P, d) pool -> (B, P)."""
    return space.pairwise_similarity(h, pool) / temperature


def listnet(pos_logits, pos_w, neg_logits, passive=False):
    """Cross entropy between the list's weights (0 for every negative) and one softmax over the
    positives and negatives.  passive skips positives already predicted more likely than their
    weight."""
    valid = pos_w > 0
    k = pos_logits.shape[1]
    log_p = torch.log_softmax(torch.cat([pos_logits.masked_fill(~valid, MASKED), neg_logits], 1), 1)[:, :k]
    if passive:
        valid = valid & ~(log_p.detach().exp() > pos_w)
    return -torch.where(valid, pos_w * log_p, torch.zeros_like(log_p)).sum(1)


def listmle(pos_logits, pos_w, neg_logits):
    """Top-k ListMLE: the Plackett-Luce likelihood of the positives coming first, in list order,
    each chosen from itself, the positives after it and every negative.  The negatives' own order
    is arbitrary, so it isn't scored."""
    valid = pos_w > 0
    pos = pos_logits.masked_fill(~valid, MASKED)
    after = torch.logcumsumexp(pos.flip(1), 1).flip(1)           # log sum over positives j >= i
    denom = torch.logaddexp(after, torch.logsumexp(neg_logits, 1, keepdim=True))
    return torch.where(valid, denom - pos, torch.zeros_like(pos)).sum(1)


def approxndcg(pos_logits, pos_w, neg_logits):
    """ApproxNDCG (Qin, Liu and Li, 2010): 1 - DCG / IDCG over the positives and negatives,
    with the list's weights as gains (2^w - 1; 0 for every negative) and each positive's rank the
    smooth estimate 1 + sum_{j != i} sigmoid(l_j - l_i).  The logits are already divided by the
    temperature, which sets how closely that tracks the true rank.  In [0, 1]; 0 for an
    empty list."""
    valid = pos_w > 0
    pos = pos_logits.masked_fill(~valid, MASKED)
    every = torch.cat([pos, neg_logits], 1)                          # (B, k + n)
    # sigmoid(l_j - l_i) summed over every j; j = i adds sigmoid(0) = 1/2.
    rank = torch.sigmoid(every[:, None, :] - pos[:, :, None]).sum(-1) + 0.5
    gain = torch.where(valid, torch.exp2(pos_w) - 1, torch.zeros_like(pos_w))
    dcg = torch.where(valid, gain / torch.log2(1 + rank), torch.zeros_like(gain)).sum(1)
    ideal = gain.sort(1, descending=True).values
    discount = torch.log2(torch.arange(ideal.shape[1], device=ideal.device, dtype=ideal.dtype) + 2)
    idcg = (ideal / discount).sum(1)
    return torch.where(idcg > 0, 1 - dcg / idcg.clamp(min=1e-12), torch.zeros_like(idcg))


def lambdarank(pos_logits, pos_w, neg_logits):
    """LambdaRank (Burges et al., 2006) as a loss (Wang et al., 2018): over every pair of a
    positive i and an item j of lower gain, the logistic loss log(1 + exp(l_j - l_i)) weighted by
    |delta NDCG|, the change in NDCG from swapping the two at their current ranks:
    |g_i - g_j| * |1 / log2(1 + r_i) - 1 / log2(1 + r_j)| / IDCG.  Gains are 2^w - 1 (0 for every
    negative); ranks come from the current logits and carry no gradient, so the gradients are
    LambdaRank's lambdas.  The logits are already divided by the temperature, the
    logistic's sharpness.  0 for an empty list."""
    valid = pos_w > 0
    pos = pos_logits.masked_fill(~valid, MASKED)
    every = torch.cat([pos, neg_logits], 1)                          # (B, k + n)
    counts = every > MASKED / 2                                      # not padding, not masked
    gain = torch.where(valid, torch.exp2(pos_w) - 1, torch.zeros_like(pos_w))
    every_gain = torch.cat([gain, torch.zeros_like(neg_logits)], 1)
    with torch.no_grad():
        # Each item's rank (from 1) by descending logit; padding and masked items sort last.
        rank = torch.empty_like(every)
        order = every.argsort(1, descending=True)
        positions = torch.arange(1, every.shape[1] + 1, device=every.device, dtype=every.dtype)
        rank.scatter_(1, order, positions.expand_as(every))
        discount = 1 / torch.log2(1 + rank)
        ideal = gain.sort(1, descending=True).values
        idcg = (ideal / torch.log2(positions[:ideal.shape[1]] + 1)).sum(1)
        k = pos.shape[1]
        delta = (gain[:, :, None] - every_gain[:, None, :]) * (discount[:, :k, None] - discount[:, None, :]).abs()
        pairs = valid[:, :, None] & counts[:, None, :] & (delta > 0)
        weight = torch.where(pairs, delta, torch.zeros_like(delta)) / idcg.clamp(min=1e-12)[:, None, None]
    return (weight * torch.nn.functional.softplus(every[:, None, :] - pos[:, :, None])).sum((1, 2))
