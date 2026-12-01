"""The feature embedding table and the pooling that turns a set of features into one embedding.

h(v) pools v's own features.  h~(v) pools its neighbours' features as cloverleaf does: with mean
pooling, all the sampled neighbours' features as one token set (flat); with attention, each
neighbour pooled from its own features and the neighbours then averaged by weight (nested), which
keeps attention's token sets to one node's features.

  mean       the weighted mean of the feature embeddings: cloverleaf's averaged model, EP-B.
  attention  multi-head self-attention over the tokens, then their weighted mean: cloverleaf's
             attention model (src/algos/ep/attention.rs).  The query, key, value and output
             projections are shared across features, so the table stays one `dims`-wide vector
             per feature.  The output projection starts at zero, so training starts from mean
             pooling.

The pooled vector becomes the node's embedding through the model's space (geometry.py): as is in
Euclidean space, or mapped into the Poincaré ball.  embed_groups returns pooled vectors, so nested
reconstructions combine neighbours before the map; embed returns embeddings in the space.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F

from .geometry import EUCLIDEAN


def weighted_mean(x, w):
    """x: (B, T, d); w: (B, T), 0 for padding.  Rows without tokens give zeros."""
    return (x * w[..., None]).sum(dim=1) / w.sum(dim=1, keepdim=True).clamp(min=1e-12)


class AttentionPool(nn.Module):
    def __init__(self, dims, heads, dropout=0.0):
        """Adds out(ctx), the output projection of the tokens' attention context, to their mean
        (cloverleaf's attention).

        dropout: in training, dropout on the added term (residual dropout), so the projection
        every node shares can't co-adapt into one consistent shift that fits the training nodes;
        at inference the term is used whole."""
        super().__init__()
        if not 0 <= dropout < 1:
            raise ValueError(f"attention_dropout must be in [0, 1), got {dropout}")
        self.heads = heads
        self.dropout = dropout
        # Each head's width is dims / heads rounded up to a multiple of 8: the fused attention
        # kernels need that, and otherwise attention falls back to PyTorch's slow math path.
        self.head_dims = -(-dims // heads // 8) * 8 if dims >= heads else 8
        inner = heads * self.head_dims
        self.qkv = nn.Linear(dims, 3 * inner, bias=False)
        self.out = nn.Linear(inner, dims, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, x, w):
        return self.attend(self.qkv(x), weighted_mean(x, w), w)

    def attend(self, qkv, x_mean, w, dropout=None):
        """Attention from already-projected tokens.  qkv: (B, T, 3 * heads * head_dims), the
        query, key and value projections of the tokens; x_mean: (B, d), the tokens' weighted
        mean.  The output projection is linear, so it's applied once to each row's weighted
        mean context rather than to every token: weighted_mean(x + out(ctx)) equals
        weighted_mean(x) + out(weighted_mean(ctx))."""
        b, t, _ = qkv.shape
        mask = w > 0
        # A row without tokens would softmax over nothing; give it one masked-in pad token.
        # Its weight is still 0, so the row pools to zeros.
        empty = ~mask.any(dim=1)
        attend = mask.clone()
        attend[empty, 0] = True
        q, k, v = qkv.view(b, t, 3, self.heads, self.head_dims).permute(2, 0, 3, 1, 4)
        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attend[:, None, None, :])
        ctx = ctx.transpose(1, 2).reshape(b, t, self.heads * self.head_dims)
        dropout = self.training if dropout is None else dropout
        return x_mean + F.dropout(self.out(weighted_mean(ctx, w)), self.dropout, dropout)


class EPModel(nn.Module):
    def __init__(self, num_features, dims, attention_heads=None, init="unit", seed=None,
                 table_dtype=torch.float32, space=EUCLIDEAN, attention_dropout=0.0, embedding_dropout=0.0):
        """attention_heads: None for mean pooling, else the attention model's heads."""
        super().__init__()
        if not 0 <= embedding_dropout < 1:
            raise ValueError(f"embedding_dropout must be in [0, 1), got {embedding_dropout}")
        if attention_dropout and attention_heads is None:
            raise ValueError("attention_dropout needs attention pooling (attention_heads)")
        # In training, dropout on each token's feature vector before it's pooled: every
        # occurrence of a feature gets its own mask.
        self.embedding_dropout = embedding_dropout
        self.space = space
        self.features = nn.Embedding(num_features, dims, sparse=True)
        g = torch.Generator().manual_seed(seed) if seed is not None else None
        with torch.no_grad():
            if init == "unit":
                # Uniform in [-1, 1), then normalised to unit length, as cloverleaf's "unit".
                weight = torch.rand(num_features, dims, generator=g) * 2 - 1
                self.features.weight.copy_(F.normalize(weight, dim=1))
            elif init == "glorot":
                limit = math.sqrt(6 / (num_features + dims))
                self.features.weight.copy_((torch.rand(num_features, dims, generator=g) * 2 - 1) * limit)
            else:
                raise ValueError(f"init must be 'unit' or 'glorot', got {init!r}")
        # Initialised in float32, then stored as table_dtype (bfloat16 halves the table).
        self.features.to(table_dtype)
        self.pool = None if attention_heads is None else AttentionPool(dims, attention_heads, attention_dropout)

    @property
    def attention(self):
        return self.pool is not None

    @property
    def device(self):
        """Where embeddings are computed: set by train.build, else wherever the table is."""
        return self.__dict__.get("_compute_device") or self.features.weight.device

    @device.setter
    def device(self, value):
        self.__dict__["_compute_device"] = torch.device(value)

    def embed(self, feature_ids, weights):
        """Node embeddings in the model's space.  feature_ids, weights: (B, T); weights are 0 for
        padding."""
        return self.space.to_space(self.embed_groups([(feature_ids, weights)])[0])

    def embed_groups(self, groups, dropout=None):
        """Pools several (feature ids, weights) groups, e.g. anchors, reconstructions and
        negatives, looking each distinct feature up once across all of them.

        A batch repeats features heavily (shared words, neighbours shared between anchors, a
        neighbour's features counted for every anchor it neighbours), so looking up unique
        features keeps the gathered rows, and the sparse gradient the optimiser has to merge,
        to the batch's distinct features rather than one row per token.

        dropout: whether embedding and attention dropout apply; None for "when training".
        """
        dropout = self.training if dropout is None else dropout
        valids = [w > 0 for _, w in groups]
        ids = torch.cat([f[v] for (f, _), v in zip(groups, valids)])
        unique, inverse = torch.unique(ids, return_inverse=True)
        # Computed in float32 whatever the table's storage type.  The table may live in host
        # memory: only this batch's distinct rows are copied over, and their gradients copied
        # back, through autograd.
        table_device = self.features.weight.device
        table = self.features(unique.to(table_device)).to(unique.device, non_blocking=True).float()
        # A token's query, key and value depend only on its feature, so they're projected once
        # per distinct feature rather than once per (padded) token.
        projected = self.pool.qkv(table) if self.attention else None
        out, start = [], 0
        for (f, w), v in zip(groups, valids):
            rows = v.nonzero(as_tuple=True)[0]
            count = len(rows)
            index = inverse[start:start + count]
            start += count
            # The weighted mean of the tokens: a scatter-sum, without padding.
            token_rows = table[index]
            if dropout and self.embedding_dropout:
                token_rows = F.dropout(token_rows, self.embedding_dropout, True)
            summed = torch.zeros(f.shape[0], table.shape[1], device=table.device, dtype=table.dtype)
            summed.index_add_(0, rows, token_rows * w[v][:, None])
            mean = summed / w.sum(dim=1, keepdim=True).clamp(min=1e-12)
            if self.attention:
                padded = torch.zeros(*f.shape, projected.shape[1], device=table.device, dtype=projected.dtype)
                padded[v] = projected[index]
                out.append(self.pool.attend(padded, mean, w, dropout))
            else:
                out.append(mean)
        return out

    def reconstruct(self, neighbours, weights):
        """A nested reconstruction h~(v) as an embedding in the model's space, from (B, K, d)
        pooled neighbours (embed_groups' output) and their (B, K) weights, 0 for padding: the
        neighbours' weighted mean, mapped into the space."""
        return self.space.to_space(weighted_mean(neighbours, weights))

    def dense_parameters(self):
        return [p for name, p in self.named_parameters() if not name.startswith("features.")]
