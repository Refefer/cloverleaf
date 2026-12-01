"""The space node embeddings live in, and how two of them are compared.

The feature table and pooling are the same in every space: a node's features are pooled (mean or
attention) into one vector.  The space decides what that vector becomes and how embeddings are
scored:

  euclidean  the pooled vector is the embedding.  Losses score pairs by cosine similarity, and the
             margin loss by Euclidean distance, as cloverleaf does.
  poincare   the pooled vector is a tangent vector at the origin of the Poincaré ball of curvature
             -c, and the embedding is its exponential map there:
               exp0(v) = tanh(sqrt(c) |v|) v / (sqrt(c) |v|)
             Pairs are scored by negative hyperbolic distance,
               d(x, y) = arcosh(1 + 2c |x - y|^2 / ((1 - c|x|^2)(1 - c|y|^2))) / sqrt(c),
             and the margin loss uses that distance.  Every step is differentiable and the
             parameters stay Euclidean, so the usual optimisers apply unchanged (no Riemannian
             gradient rescaling or projection after updates).

             Features pool as tangent vectors: a weighted mean, mapped into the ball after, the
             choice hyperbolic GCNs make for aggregation.  It works with attention.

             max_tangent_norm clips the pooled tangent vector's norm before exp0, as hyperbolic
             metric-learning models do: points then stay well inside the ball, away from the edge
             where gradients vanish and float32 loses precision.

Hyperbolic distance grows exponentially towards the ball's edge, so a tree's levels fit in few
dimensions, which Euclidean space needs many for.
"""
import math

import torch
import torch.nn.functional as F


class Euclidean:
    name = "euclidean"

    def to_space(self, v):
        return v

    def distance(self, x, y):
        """Broadcasting over leading dimensions."""
        return torch.linalg.vector_norm(x - y, dim=-1)

    def pairwise_distance(self, x, pool):
        """(B, d) against (P, d) -> (B, P)."""
        return torch.cdist(x, pool)

    def origin_distance(self, x):
        return torch.linalg.vector_norm(x, dim=-1)

    def similarity(self, x, y):
        """Cosine similarity, broadcasting over leading dimensions."""
        return (F.normalize(x, dim=-1) * F.normalize(y, dim=-1)).sum(-1)

    def pairwise_similarity(self, x, pool):
        """(B, d) against (P, d) -> (B, P), one matrix multiply."""
        return F.normalize(x, dim=-1) @ F.normalize(pool, dim=-1).T


class Poincare:
    name = "poincare"

    def __init__(self, curvature=1.0, max_tangent_norm=None, boundary=1e-5):
        """boundary: points are kept at least this far (relatively) inside the ball's edge,
        where float32 can no longer tell 1 - c|x|^2 from zero."""
        if not curvature > 0:
            raise ValueError(f"curvature must be > 0, got {curvature}")
        if max_tangent_norm is not None and not max_tangent_norm > 0:
            raise ValueError(f"max_tangent_norm must be > 0, got {max_tangent_norm}")
        self.max_tangent_norm = max_tangent_norm
        if not 0 < boundary < 1:
            raise ValueError(f"boundary must be in (0, 1), got {boundary}")
        self.c = float(curvature)
        self.sqrt_c = math.sqrt(self.c)
        # exp0 maps a tangent vector of norm s to radius tanh(sqrt(c) s) / sqrt(c); capping
        # sqrt(c) s here keeps the radius at most (1 - boundary) / sqrt(c).
        self.max_scaled_norm = math.atanh(1 - boundary)

    def exp0(self, v):
        """exp0(v), in float32, after clipping |v| to max_tangent_norm.  A zero vector maps to the
        origin with a zero gradient."""
        v = v.float()
        norm = torch.sqrt((v * v).sum(-1, keepdim=True) + 1e-30)
        if self.max_tangent_norm is not None:
            clipped = norm.clamp(max=self.max_tangent_norm)
            v, norm = v * (clipped / norm), clipped
        scaled = (self.sqrt_c * norm).clamp(max=self.max_scaled_norm)
        return torch.tanh(scaled) / (self.sqrt_c * norm) * v

    def to_space(self, v):
        """A pooled tangent vector as a point of the ball."""
        return self.exp0(v)

    def origin_distance(self, x):
        """d(0, x) = 2 artanh(sqrt(c) |x|) / sqrt(c)."""
        norm = torch.sqrt((x * x).sum(-1) + 1e-30)
        return 2 * torch.atanh((self.sqrt_c * norm).clamp(max=1 - 1e-7)) / self.sqrt_c

    def log0(self, x):
        """The inverse of to_space: the tangent vector at the origin that maps to x."""
        x = x.float()
        norm = torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-30)
        scaled = (self.sqrt_c * norm).clamp(max=1 - 1e-7)
        return torch.atanh(scaled) / (self.sqrt_c * norm) * x

    def _arcosh_1p(self, u):
        """arcosh(1 + u) / sqrt(c) for u >= 0.  arcosh's slope is infinite at 1, so u is floored
        just above 0: there the clamp passes no gradient, rather than 0 * inf = nan for pairs
        that coincide (e.g. an anchor against itself in a masked-out pool slot)."""
        u = u.clamp(min=1e-9)
        return torch.log1p(u + torch.sqrt(u * (u + 2))) / self.sqrt_c

    def distance(self, x, y):
        """Broadcasting over leading dimensions."""
        diff2 = ((x - y) ** 2).sum(-1)
        denom = (1 - self.c * (x * x).sum(-1)) * (1 - self.c * (y * y).sum(-1))
        return self._arcosh_1p(2 * self.c * diff2 / denom.clamp(min=1e-15))

    def pairwise_distance(self, x, pool):
        """(B, d) against (P, d) -> (B, P), through one matrix multiply."""
        xx, yy = (x * x).sum(-1), (pool * pool).sum(-1)
        diff2 = (xx[:, None] + yy[None, :] - 2 * x @ pool.T).clamp(min=0)
        denom = (1 - self.c * xx)[:, None] * (1 - self.c * yy)[None, :]
        return self._arcosh_1p(2 * self.c * diff2 / denom.clamp(min=1e-15))

    def similarity(self, x, y):
        return -self.distance(x, y)

    def pairwise_similarity(self, x, pool):
        return -self.pairwise_distance(x, pool)


EUCLIDEAN = Euclidean()
GEOMETRIES = ("euclidean", "poincare")


def make(name, curvature=1.0, max_tangent_norm=None):
    if name == "euclidean":
        return EUCLIDEAN
    if name == "poincare":
        return Poincare(curvature, max_tangent_norm)
    raise ValueError(f"geometry must be one of {', '.join(GEOMETRIES)}, got {name!r}")
