"""Mathematical verification of PolarReg (2611.31216) and Adapted-Sinkhorn AW_2."""

from __future__ import annotations

import torch

from fin_jepa.losses.adapted_sinkhorn import (
    LatentAdaptedWassersteinLoss,
    adapted_sinkhorn_tree_distance,
    sinkhorn_divergence,
)
from fin_jepa.losses.polar_reg import PolarRegLoss, RDMRegLoss, SIGRegLoss


def test_polar_reg_penalizes_collapse_and_propagates_clean_gradients() -> None:
    torch.manual_seed(7)
    loss_fn = PolarRegLoss()

    healthy = torch.randn(128, 32, requires_grad=True)
    collapsed = (torch.ones(128, 32) + 1e-3 * torch.randn(128, 32)).requires_grad_(True)

    out_healthy = loss_fn(healthy)
    out_collapsed = loss_fn(collapsed)

    assert float(out_collapsed["loss"].item()) > 10.0 * float(out_healthy["loss"].item())

    out_collapsed["loss"].backward()
    assert collapsed.grad is not None
    assert torch.isfinite(collapsed.grad).all()
    assert float(collapsed.grad.abs().max().item()) > 0.0


def test_sigreg_and_rdmreg_baselines_run_with_finite_gradients() -> None:
    torch.manual_seed(11)
    z = torch.randn(64, 32, requires_grad=True)
    for reg in (SIGRegLoss(num_slices=64), RDMRegLoss(num_slices=64)):
        z.grad = None
        out = reg(z)
        assert torch.isfinite(out["loss"])
        out["loss"].backward()
        assert z.grad is not None and torch.isfinite(z.grad).all()


def test_adapted_sinkhorn_detects_backhoff_veraguas_filtration_leak() -> None:
    """Verify the classic Backhoff-Veraguas et al. (2020) counterexample:

    Process X^eps = (X_1, X_2) = (eps*xi, xi) with xi in {-1, +1} leaks the future at t=1.
    Process X^0   = (Y_1, Y_2) = (0,      xi) reveals zero information at t=1.

    Ordinary W_2(X^eps, X^0) -> 0 as eps -> 0, whereas Adapted Wasserstein AW_2^2 >= 1!
    """
    eps = 1e-3
    # Joint paths for ordinary W_2: 2 atoms each in R^2
    x_paths = torch.tensor([[[-eps, -1.0], [eps, 1.0]]], dtype=torch.float32)
    y_paths = torch.tensor([[[0.0, -1.0], [0.0, 1.0]]], dtype=torch.float32)
    ordinary_w2_sq = float(sinkhorn_divergence(x_paths, y_paths, epsilon=0.01, n_iters=40).item())

    # Conditional transition trees for exact 2-step Adapted-Sinkhorn:
    # X^eps: step 1 has 2 nodes (-eps, +eps), each transitions deterministically to -1 or +1
    x_step1 = torch.tensor([[-eps], [eps]], dtype=torch.float32)
    x_step2_given_1 = torch.tensor([[[-1.0]], [[1.0]]], dtype=torch.float32)
    # X^0: step 1 has 1 node (0.0), which branches 50/50 to {-1, +1}
    y_step1 = torch.tensor([[0.0]], dtype=torch.float32)
    y_step2_given_1 = torch.tensor([[[-1.0], [1.0]]], dtype=torch.float32)

    aw2_sq = float(
        adapted_sinkhorn_tree_distance(
            x_step1, x_step2_given_1, y_step1, y_step2_given_1, epsilon=0.01, n_iters=40
        ).item()
    )

    assert ordinary_w2_sq < 0.02
    assert aw2_sq > 0.85


def test_latent_adapted_wasserstein_loss_backward() -> None:
    torch.manual_seed(19)
    loss_fn = LatentAdaptedWassersteinLoss(num_particles=6, num_neighbors=6)
    ctx = torch.randn(16, 32)
    pred_mu = torch.randn(16, 4, 32, requires_grad=True)
    pred_log_std = torch.zeros(16, 4, 32, requires_grad=True)
    tgt = torch.randn(16, 4, 32)

    out = loss_fn(ctx, pred_mu, pred_log_std, tgt)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert pred_mu.grad is not None and torch.isfinite(pred_mu.grad).all()
    assert pred_log_std.grad is not None and torch.isfinite(pred_log_std.grad).all()
