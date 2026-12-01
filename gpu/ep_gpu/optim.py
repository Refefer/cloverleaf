"""Optimiser for the feature table: lazy, sparse updates with a choice of how much state to keep.

The table is the bulk of training memory, and Adam keeps two more copies of it.  Per feature, with
d dims and a float32 table:

  Optimizer.adam(), .adamw(rate)  full first and second moments              12d bytes
  Optimizer.rowwise_adam()        full first moment, one second moment/row   8d + 4
  Optimizer.rowwise_adagrad()     one accumulated squared gradient per row   4d + 4  (FBGEMM's and
                                                                  TorchRec's default for embeddings)

A bfloat16 table halves the 4d.  Its updates are computed in float32 and written back with
stochastic rounding, which keeps small steps on average instead of rounding them all away.

Only rows with a gradient are updated (and, for Adam, their moments decayed); AdamW's weight
decay applies to every row once per pass.  These are cloverleaf's optimisers
(src/algos/grad_utils/optimizer.rs), update for update.

EpochGradients sums a whole pass's gradients so one step can apply them at its end (cloverleaf's
update_frequency "epoch").
"""
import math

import torch

from .spec import Adam, AdamW, Optimizer, RowwiseAdagrad, RowwiseAdam


def stochastic_round_bf16(x, generator=None):
    """float32 -> bfloat16, rounding each value's magnitude up with probability equal to how far
    it lies toward the next representable value, so the result equals x in expectation."""
    bits = x.contiguous().view(torch.int32)
    noise = torch.randint(0, 1 << 16, x.shape, device=x.device, dtype=torch.int32, generator=generator)
    # Adding below the kept 16 bits carries into them with exactly that probability; clearing the
    # low bits then makes the conversion exact.
    return ((bits + noise) & -65536).view(torch.float32).to(torch.bfloat16)


class SparseTableOptimizer:
    """kind: a spec.Optimizer.  Updates are numbered by the trainer (`step(t)`, t from 1): the
    bias corrections use the count of updates so far, whether or not a row was in all of them,
    as cloverleaf's optimisers do."""

    def __init__(self, weight, kind=Adam(), lr=0.01, betas=(0.9, 0.999), eps=1e-8, generator=None):
        if not isinstance(kind, Optimizer):
            raise ValueError(f"optimizer must be an Optimizer, e.g. Optimizer.adam(), got {kind!r}")
        n, d = weight.shape
        device = weight.device
        self.weight, self.kind, self.lr = weight, kind, lr
        self.beta1, self.beta2 = betas
        self.eps, self.generator = eps, generator
        self.weight_decay = kind.weight_decay if isinstance(kind, AdamW) else 0.0
        self.m = torch.zeros(n, d, device=device) if not isinstance(kind, RowwiseAdagrad) else None
        self.v = torch.zeros(n, d, device=device) if isinstance(kind, (Adam, AdamW)) else torch.zeros(n, device=device)

    def zero_grad(self):
        self.weight.grad = None

    def state_bytes(self):
        return sum(t.numel() * t.element_size() for t in (self.m, self.v) if t is not None)

    @torch.no_grad()
    def step(self, t, noise=0.0):
        """Update number `t` (from 1) with the table's sparse gradient.  noise: the standard
        deviation of Gaussian noise added to every updated row's gradient."""
        grad = self.weight.grad
        if grad is None:
            return
        grad = grad.coalesce()
        self.update(grad.indices()[0], grad.values().float(), t, noise)

    @torch.no_grad()
    def update(self, rows, g, t, noise=0.0):
        """Updates distinct `rows` with their float32 gradients `g`, as update number `t`.  Rows
        whose gradient has a NaN are skipped, and so are rows whose gradient is all zero: features
        of nodes that had no loss, which cloverleaf never collects a gradient for, and which
        Adam's momentum would otherwise still move."""
        ok = ~torch.isnan(g).any(dim=1) & (g != 0).any(dim=1)
        if not ok.all():
            rows, g = rows[ok], g[ok]
        if not len(rows):
            return
        if noise > 0:
            g = g + noise * torch.randn(g.shape, device=g.device, generator=self.generator)
        if isinstance(self.kind, RowwiseAdagrad):
            v = self.v[rows] + g.pow(2).mean(dim=1)
            self.v[rows] = v
            update = g / (v.sqrt() + self.eps)[:, None]
        else:
            assert self.m is not None
            m = self.m[rows] * self.beta1 + (1 - self.beta1) * g
            self.m[rows] = m
            if isinstance(self.kind, RowwiseAdam):
                v = self.v[rows] * self.beta2 + (1 - self.beta2) * g.pow(2).mean(dim=1)
                denom = ((v / (1 - self.beta2 ** t)).sqrt() + self.eps)[:, None]
            else:
                v = self.v[rows] * self.beta2 + (1 - self.beta2) * g.pow(2)
                denom = (v / (1 - self.beta2 ** t)).sqrt() + self.eps
            self.v[rows] = v
            update = m / (1 - self.beta1 ** t) / denom
        self._write(rows, self.weight[rows].float() - self.lr * update)

    def _write(self, rows, new):
        if self.weight.dtype == torch.bfloat16:
            new = stochastic_round_bf16(new, self.generator)
        self.weight[rows] = new.to(self.weight.dtype)

    @torch.no_grad()
    def end_pass(self, schedule_multiplier, chunk_rows=1 << 18):
        """AdamW's weight decay, once per pass: every row is multiplied by
        exp(-schedule_multiplier * weight_decay), whether or not it had a gradient."""
        if not (self.weight_decay > 0 and schedule_multiplier > 0):
            return
        factor = math.exp(-schedule_multiplier * self.weight_decay)
        for s in range(0, self.weight.shape[0], chunk_rows):
            rows = slice(s, s + chunk_rows)
            self._write(rows, self.weight[rows].float() * factor)


class EpochGradients:
    """Sums the feature table's sparse gradients over a pass; `apply` then takes one optimiser
    step with the sums of every row that received any, leaving untouched rows (and, for Adam,
    their moments) alone, as a batch step does.  Keeps a float32 table the size of the weights,
    on the same device, and applies in chunks of rows so the step's temporaries stay small."""

    def __init__(self, weight, chunk_rows=1 << 16):
        self.sums = torch.zeros(weight.shape, device=weight.device)
        self.touched = torch.zeros(weight.shape[0], dtype=torch.bool, device=weight.device)
        self.chunk_rows = chunk_rows

    def state_bytes(self):
        return self.sums.numel() * self.sums.element_size() + self.touched.numel()

    @torch.no_grad()
    def add(self, grad):
        """Adds a sparse gradient (the table's .grad after a backward pass)."""
        if grad is None:
            return
        grad = grad.coalesce()
        rows = grad.indices()[0]
        self.sums.index_add_(0, rows, grad.values().float())
        self.touched[rows] = True

    @torch.no_grad()
    def apply(self, optimizer, t, noise=0.0):
        """Update number `t` of `optimizer` with the summed gradients, then resets the sums."""
        rows = self.touched.nonzero().squeeze(1)
        if len(rows) == 0:
            return
        for s in range(0, len(rows), self.chunk_rows):
            chunk = rows[s:s + self.chunk_rows]
            optimizer.update(chunk, self.sums[chunk], t, noise)
            self.sums[chunk] = 0
        self.touched.zero_()
