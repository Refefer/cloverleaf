import pytest
import torch

from ep_gpu import Optimizer
from ep_gpu.optim import EpochGradients, SparseTableOptimizer, stochastic_round_bf16

ADAM, ROW_ADAM, ROW_ADAGRAD = Optimizer.adam(), Optimizer.rowwise_adam(), Optimizer.rowwise_adagrad()


def sparse_grad(n, d, rows, values):
    return torch.sparse_coo_tensor(torch.tensor([rows]), torch.tensor(values, dtype=torch.float32), (n, d),
                                   check_invariants=True)


def test_adam_matches_torch_sparse_adam():
    torch.manual_seed(0)
    ours = torch.nn.Parameter(torch.randn(6, 3))
    ref = torch.nn.Parameter(ours.detach().clone())
    opt = SparseTableOptimizer(ours, ADAM, lr=0.1)
    ref_opt = torch.optim.SparseAdam([ref], lr=0.1)
    for step in range(5):
        rows = [step % 6, (step + 2) % 6]
        values = torch.randn(2, 3).tolist()
        ours.grad = sparse_grad(6, 3, rows, values)
        ref.grad = sparse_grad(6, 3, rows, values)
        opt.step(step + 1)
        ref_opt.step()
        assert torch.allclose(ours, ref, atol=1e-6), step


def test_rowwise_adagrad_formula():
    w = torch.nn.Parameter(torch.zeros(3, 2))
    opt = SparseTableOptimizer(w, ROW_ADAGRAD, lr=0.5)
    w.grad = sparse_grad(3, 2, [1], [[3.0, 4.0]])
    opt.step(1)
    # G = mean(9, 16) = 12.5; step = 0.5 * g / sqrt(12.5)
    expected = -0.5 * torch.tensor([3.0, 4.0]) / 12.5 ** 0.5
    assert torch.allclose(w[1], expected, atol=1e-6)
    assert torch.equal(w[0], torch.zeros(2)) and torch.equal(w[2], torch.zeros(2))
    # The accumulator keeps growing, with no bias correction whatever the update number:
    # G = 12.5 + mean(1, 1) = 13.5.
    w.grad = sparse_grad(3, 2, [1], [[1.0, -1.0]])
    opt.step(7)
    assert torch.allclose(w[1], expected - 0.5 * torch.tensor([1.0, -1.0]) / (13.5 ** 0.5 + 1e-8), atol=1e-6)


def test_rowwise_adam_first_step_scales_by_the_rows_rms():
    w = torch.nn.Parameter(torch.zeros(2, 2))
    opt = SparseTableOptimizer(w, ROW_ADAM, lr=0.1)
    w.grad = sparse_grad(2, 2, [0], [[3.0, 4.0]])
    opt.step(1)
    # Bias-corrected m = g and v = mean(g^2), so the step is lr * g / rms(g).
    expected = -0.1 * torch.tensor([3.0, 4.0]) / 12.5 ** 0.5
    assert torch.allclose(w[0], expected, atol=1e-5)


def test_rowwise_adam_formula_with_an_explicit_update_number():
    """m per coordinate, one v per row from the mean squared gradient, both corrected by the
    trainer's update number, not by how often the row was updated."""
    w = torch.nn.Parameter(torch.zeros(2, 2))
    opt = SparseTableOptimizer(w, ROW_ADAM, lr=0.1)
    g1, g2 = torch.tensor([3.0, 4.0]), torch.tensor([1.0, -2.0])
    w.grad = sparse_grad(2, 2, [0], [g1.tolist()])
    opt.step(1)
    first = w[0].detach().clone()
    w.grad = sparse_grad(2, 2, [0], [g2.tolist()])
    opt.step(5)                                           # the row sat out updates 2-4
    m = 0.9 * (0.1 * g1) + 0.1 * g2
    v = 0.999 * (0.001 * 12.5) + 0.001 * 2.5
    expected = first - 0.1 * (m / (1 - 0.9 ** 5)) / ((v / (1 - 0.999 ** 5)) ** 0.5 + 1e-8)
    assert torch.allclose(w[0], expected, atol=1e-6)


def test_adam_bias_correction_uses_the_update_number():
    w = torch.nn.Parameter(torch.zeros(1, 2))
    opt = SparseTableOptimizer(w, ADAM, lr=0.1)
    g = torch.tensor([2.0, -3.0])
    w.grad = sparse_grad(1, 2, [0], [g.tolist()])
    opt.step(4)
    m, v = 0.1 * g, 0.001 * g ** 2
    expected = -0.1 * (m / (1 - 0.9 ** 4)) / ((v / (1 - 0.999 ** 4)).sqrt() + 1e-8)
    assert torch.allclose(w[0], expected, atol=1e-6)


@pytest.mark.parametrize("kind", [ADAM, ROW_ADAM, ROW_ADAGRAD, Optimizer.adamw(0.1)])
def test_rows_with_a_zero_or_nan_gradient_are_skipped(kind):
    """A feature of a node that had no loss gets a zero gradient row: it must not move, even
    with momentum from earlier updates.  A NaN row is dropped rather than poisoning the table."""
    w = torch.nn.Parameter(torch.ones(4, 2))
    opt = SparseTableOptimizer(w, kind, lr=0.1)
    w.grad = sparse_grad(4, 2, [0, 1, 2], [[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]])
    opt.step(1)
    after_first = w.detach().clone()
    state = [t.clone() for t in (opt.m, opt.v) if t is not None]
    w.grad = sparse_grad(4, 2, [0, 1, 2], [[0.0, 0.0], [float("nan"), 1.0], [1.0, 2.0]])
    opt.step(2)
    assert torch.equal(w[:2], after_first[:2]) and torch.equal(w[3], torch.ones(2))
    assert not torch.equal(w[2], after_first[2]) and torch.isfinite(w).all()
    for before, now in zip(state, [t for t in (opt.m, opt.v) if t is not None]):
        assert torch.equal(before[:2], now[:2]), "their moments aren't decayed either"


def test_gradient_noise_is_added_to_the_updated_rows_only():
    w = torch.nn.Parameter(torch.zeros(3, 2000))
    opt = SparseTableOptimizer(w, ROW_ADAGRAD, lr=1.0, generator=torch.Generator().manual_seed(0))
    w.grad = sparse_grad(3, 2000, [1], [[1.0] * 2000])
    opt.step(1, noise=0.5)
    assert torch.equal(w[0], torch.zeros(2000)) and torch.equal(w[2], torch.zeros(2000))
    # The step is -(1 + 0.5 z) / rms(1 + 0.5 z): spread 0.5 / sqrt(1.25) around -1 / sqrt(1.25).
    assert abs(w[1].std().item() - 0.5 / 1.25 ** 0.5) < 0.03
    assert abs(w[1].mean().item() + 1 / 1.25 ** 0.5) < 0.03


def test_adamw_decays_every_row_at_the_end_of_a_pass():
    w = torch.nn.Parameter(torch.tensor([[1.0, -2.0], [3.0, 0.5]]))
    opt = SparseTableOptimizer(w, Optimizer.adamw(0.5), lr=0.1)
    opt.end_pass(0.4)
    assert torch.allclose(w, torch.tensor([[1.0, -2.0], [3.0, 0.5]]) * torch.exp(torch.tensor(-0.2)))
    before = w.detach().clone()
    opt.end_pass(0.0)                                      # a zero multiplier: no decay
    assert torch.equal(w, before)
    # A huge rate shrinks towards zero but never flips a sign.
    SparseTableOptimizer(w, Optimizer.adamw(50.0)).end_pass(1.0)
    assert (w.sign() == before.sign()).all() or (w.abs() < 1e-6).all()


@pytest.mark.parametrize("kind", [ADAM, ROW_ADAM, ROW_ADAGRAD])
def test_only_adamw_decays(kind):
    w = torch.nn.Parameter(torch.ones(2, 2))
    SparseTableOptimizer(w, kind).end_pass(1.0)
    assert torch.equal(w, torch.ones(2, 2))


def test_adamw_updates_as_adam():
    grads = [sparse_grad(3, 2, [0, 2], [[1.0, -2.0], [0.5, 0.25]]), sparse_grad(3, 2, [2], [[-1.0, 3.0]])]
    out = []
    for kind in (ADAM, Optimizer.adamw(0.3)):
        w = torch.nn.Parameter(torch.ones(3, 2))
        opt = SparseTableOptimizer(w, kind, lr=0.1)
        for t, grad in enumerate(grads, 1):
            w.grad = grad
            opt.step(t)
        out.append(w.detach().clone())
    assert torch.equal(*out)


def test_adamw_decay_on_a_bfloat16_table_is_unbiased():
    w = torch.nn.Parameter(torch.ones(1, 20000, dtype=torch.bfloat16))
    opt = SparseTableOptimizer(w, Optimizer.adamw(0.001), generator=torch.Generator().manual_seed(0))
    for _ in range(10):
        opt.end_pass(1.0)
    assert abs(w.float().mean().item() - torch.exp(torch.tensor(-0.01)).item()) < 2e-4


@pytest.mark.parametrize("kind,extra", [(ADAM, 2 * 6 * 4), (Optimizer.adamw(0.1), 2 * 6 * 4), (ROW_ADAM, 6 * 4 + 4), (ROW_ADAGRAD, 4)])
def test_state_size_per_row(kind, extra):
    opt = SparseTableOptimizer(torch.nn.Parameter(torch.zeros(10, 6)), kind)
    assert opt.state_bytes() == 10 * extra


@pytest.mark.parametrize("bad", ["adam", "sgd", None])
def test_optimizers_are_typed(bad):
    with pytest.raises(ValueError):
        SparseTableOptimizer(torch.nn.Parameter(torch.zeros(2, 2)), bad)


@pytest.mark.parametrize("rate", [-0.1, float("nan"), float("inf"), "0.1"])
def test_adamw_checks_its_rate(rate):
    with pytest.raises(ValueError):
        Optimizer.adamw(rate)


def test_stochastic_rounding_is_unbiased_and_lands_on_neighbours():
    x = torch.full((200000,), 1.0 + 2 ** -10)       # between bf16 neighbours 1 and 1 + 2^-7
    r = stochastic_round_bf16(x, torch.Generator().manual_seed(0)).float()
    assert set(r.unique().tolist()) == {1.0, 1.0 + 2 ** -7}
    assert abs(r.mean().item() - x[0].item()) < 2e-5
    neg = stochastic_round_bf16(-x, torch.Generator().manual_seed(1)).float()
    assert abs(neg.mean().item() + x[0].item()) < 2e-5


def test_bfloat16_table_keeps_small_updates_on_average():
    w = torch.nn.Parameter(torch.ones(1, 4000, dtype=torch.bfloat16))
    opt = SparseTableOptimizer(w, ROW_ADAGRAD, lr=1e-3, generator=torch.Generator().manual_seed(0))
    for t in range(1, 11):
        w.grad = torch.sparse_coo_tensor(torch.tensor([[0]]), torch.ones(1, 4000, dtype=torch.bfloat16), (1, 4000))
        opt.step(t)
    # Each step moves 1e-3 / sqrt(k), far below bf16's spacing (2^-7) near 1, yet on average the
    # weights move by the full amount: sum_k 1e-3 / sqrt(k) for k = 1..10.
    expected = 1 - sum(1e-3 / k ** 0.5 for k in range(1, 11))
    assert abs(w.float().mean().item() - expected) < 5e-4


@pytest.mark.parametrize("kind", [ADAM, ROW_ADAM, ROW_ADAGRAD])
@pytest.mark.parametrize("chunk_rows", [1, 2, 1 << 16])
def test_epoch_gradients_take_one_step_with_the_summed_gradient(kind, chunk_rows):
    torch.manual_seed(0)
    start = torch.randn(6, 3)
    batches = [([0, 2], torch.randn(2, 3)), ([2, 3], torch.randn(2, 3)), ([0, 0, 5], torch.randn(3, 3))]
    summed = torch.zeros(6, 3)
    for rows, values in batches:
        summed.index_add_(0, torch.tensor(rows), values)

    ref = torch.nn.Parameter(start.clone())
    ref_opt = SparseTableOptimizer(ref, kind, lr=0.1)
    ref.grad = sparse_grad(6, 3, [0, 2, 3, 5], summed[[0, 2, 3, 5]].tolist())
    ref_opt.step(1)

    w = torch.nn.Parameter(start.clone())
    opt = SparseTableOptimizer(w, kind, lr=0.1)
    acc = EpochGradients(w, chunk_rows=chunk_rows)
    for rows, values in batches:
        acc.add(sparse_grad(6, 3, rows, values.tolist()))
    assert torch.equal(w, start)                       # nothing moves until the pass ends
    acc.apply(opt, 1)
    assert torch.allclose(w, ref, atol=1e-6)
    assert torch.equal(w[[1, 4]], start[[1, 4]])       # untouched rows stay put
    assert not acc.touched.any() and not acc.sums.any()


def test_epoch_gradients_with_nothing_added_take_no_step():
    w = torch.nn.Parameter(torch.ones(3, 2))
    opt = SparseTableOptimizer(w, ROW_ADAGRAD, lr=0.1)
    EpochGradients(w).apply(opt, 1)
    assert not opt.v.any() and torch.equal(w, torch.ones(3, 2))
