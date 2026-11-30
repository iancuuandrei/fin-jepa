"""Verification tests for CoupledOUMixtureLoss, exact Gaussian AW_2, stress law, and diagnostics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from fin_jepa.losses.ou_likelihood import (
    CoupledOUMixtureLoss,
    closed_form_gaussian_aw2_sq,
    coupled_ou_conditional_cov,
    exact_stress_exceedance_prob,
)
from fin_jepa.losses.polar_reg import PolarRegLoss

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from colab_train_blackwell import build_parser, run_training  # noqa: E402


def test_coupled_ou_likelihood_recovers_exact_mean_spread_and_correlation() -> None:
    """On a 64-D stationary OU superposition, CoupledOUMixtureLoss must recover truth to ~0.02."""
    torch.manual_seed(13)
    horizons = torch.tensor([1.0, 4.0, 15.0, 60.0], dtype=torch.float32)
    true_poles = torch.tensor([0.30, 0.025], dtype=torch.float32)
    true_weights = torch.tensor([0.55, 0.45], dtype=torch.float32)

    # Exact ground-truth kernel G(h) and conditional covariance C(h_a, h_b)
    true_g = (true_weights.unsqueeze(0) * torch.exp(-horizons.unsqueeze(1) * true_poles)).sum(-1)
    true_cov = coupled_ou_conditional_cov(
        true_poles.unsqueeze(0), true_weights.unsqueeze(0), horizons, jitter=1e-6
    ).squeeze(0)
    true_chol = torch.linalg.cholesky(true_cov)
    true_std = torch.sqrt(torch.diagonal(true_cov))
    true_corr_01 = float(true_cov[0, 1] / (true_std[0] * true_std[1]))

    # Generate stationary 64-D samples (N = 4096) with z_t ~ N(0, I_64)
    n_samples, d = 4096, 64
    z_ctx = torch.randn(n_samples, d)
    eps = torch.randn(n_samples, 4, d)
    z_tgt = true_g.view(1, 4, 1) * z_ctx.unsqueeze(1) + torch.einsum("ij,bjd->bid", true_chol, eps)

    # Learn 4 log-spaced poles + simplex weights from scratch under CoupledOUMixtureLoss
    raw_poles = torch.nn.Parameter(torch.tensor([-0.5, -1.5, -2.5, -3.5]))
    raw_weights = torch.nn.Parameter(torch.zeros(4))
    opt = torch.optim.Adam([raw_poles, raw_weights], lr=0.05)
    criterion = CoupledOUMixtureLoss(jitter=1e-5, use_sparse_gates=False)

    for _ in range(180):
        opt.zero_grad()
        poles = F.softplus(raw_poles).view(1, 1, 4).expand(n_samples, 1, 4)
        weights = F.softmax(raw_weights, dim=0).view(1, 1, 4).expand(n_samples, 1, 4)
        g_hat = (
            weights[:, :, None, :] * torch.exp(-horizons.view(1, 1, 4, 1) * poles.unsqueeze(2))
        ).sum(-1)  # (B, 1, H)
        mu_hat = g_hat.unsqueeze(-1) * z_ctx.unsqueeze(1).unsqueeze(2)  # (B, 1, H, D)
        gates = torch.ones((n_samples, 1))
        out = criterion(mu_hat, poles, weights, gates, horizons, z_tgt)
        out["loss"].backward()
        opt.step()

    with torch.no_grad():
        p_f = F.softplus(raw_poles)
        w_f = F.softmax(raw_weights, dim=0)
        g_learned = (w_f.unsqueeze(0) * torch.exp(-horizons.unsqueeze(1) * p_f)).sum(-1)
        cov_learned = coupled_ou_conditional_cov(
            p_f.unsqueeze(0), w_f.unsqueeze(0), horizons, jitter=1e-6
        ).squeeze(0)
        std_learned = torch.sqrt(torch.diagonal(cov_learned))
        corr_01_learned = float(cov_learned[0, 1] / (std_learned[0] * std_learned[1]))

    assert torch.allclose(g_learned, true_g, atol=0.025)
    assert torch.allclose(std_learned, true_std, atol=0.025)
    assert abs(corr_01_learned - true_corr_01) < 0.03


def test_coupled_ou_mixture_preserves_bimodal_regime_branches() -> None:
    """Two-expert mixture NLL must recover +2 / -2 regime paths instead of collapsing to 0."""
    torch.manual_seed(7)
    n_samples, n_h, d = 512, 4, 8
    horizons = torch.tensor([1.0, 4.0, 15.0, 60.0])

    # 50/50 bimodal paths: whole 4-step trajectory sits around +2.0 or -2.0
    branch = (torch.randint(0, 2, (n_samples, 1, 1)).float() * 2.0 - 1.0) * 2.0
    z_tgt = branch + 0.35 * torch.randn(n_samples, n_h, d)

    # 2 experts initialized with small asymmetry
    mu_params = torch.nn.Parameter(torch.tensor([[[[0.4]], [[-0.4]]]]).expand(1, 2, n_h, d).clone())
    poles = torch.full((n_samples, 2, 2), 0.15)
    weights = torch.full((n_samples, 2, 2), 0.5)
    log_scale = torch.nn.Parameter(torch.zeros(1, 2, d))
    gates = torch.full((n_samples, 2), 0.5)

    criterion = CoupledOUMixtureLoss(jitter=1e-4, use_sparse_gates=False)
    opt = torch.optim.Adam([mu_params, log_scale], lr=0.08)

    for _ in range(120):
        opt.zero_grad()
        out = criterion(
            mu_params.expand(n_samples, 2, n_h, d),
            poles,
            weights,
            gates,
            horizons,
            z_tgt,
            expert_log_scale=log_scale.expand(n_samples, 2, d),
        )
        out["loss"].backward()
        opt.step()

    means_final = mu_params.detach().squeeze(0).mean(dim=(1, 2))  # (2,)
    assert float(means_final.max().item()) > 1.75
    assert float(means_final.min().item()) < -1.75

    # Verify single collapsed Gaussian (mean 0) has strictly much worse NLL
    single_nll = criterion(
        torch.zeros(n_samples, 1, n_h, d),
        poles[:, :1],
        weights[:, :1],
        torch.ones(n_samples, 1),
        horizons,
        z_tgt,
    )["loss"]
    assert float(out["loss"].item()) < float(single_nll.item()) - 0.5


def test_closed_form_gaussian_aw2_and_noncentral_chi2_stress_law() -> None:
    """Verify exact Gunasingam-Wong Cholesky AW_2^2 and exact noncentral chi-square stress law."""
    horizons = torch.tensor([1.0, 4.0, 15.0, 60.0])
    p1 = torch.tensor([[0.25, 0.03]])
    w1 = torch.tensor([[0.6, 0.4]])
    p2 = torch.tensor([[0.08, 0.01]])
    w2 = torch.tensor([[0.3, 0.7]])

    c1 = coupled_ou_conditional_cov(p1, w1, horizons)
    c2 = coupled_ou_conditional_cov(p2, w2, horizons)
    # Strictly SPD
    assert bool((torch.linalg.eigvalsh(c1) > 0).all())
    assert bool((torch.linalg.eigvalsh(c2) > 0).all())

    l1 = torch.linalg.cholesky(c1)
    l2 = torch.linalg.cholesky(c2)
    mu1 = torch.zeros(1, 4)
    mu2 = torch.ones(1, 4) * 0.5

    d_self = closed_form_gaussian_aw2_sq(mu1, l1, mu1, l1)
    d_12 = closed_form_gaussian_aw2_sq(mu1, l1, mu2, l2)
    d_21 = closed_form_gaussian_aw2_sq(mu2, l2, mu1, l1)
    assert float(d_self.item()) == pytest.approx(0.0, abs=1e-6)
    assert float(d_12.item()) > 1.0
    assert float(d_12.item()) == pytest.approx(float(d_21.item()), rel=1e-6)

    # Exact noncentral chi-square stress forecast vs 50,000-sample Monte Carlo
    exact_p = float(exact_stress_exceedance_prob(11.0, 0.84, 10.0, dim=64))
    rng = np.random.default_rng(13)
    z0 = np.zeros(64, dtype=np.float64)
    z0[0] = 11.0
    z1 = 0.84 * z0[None, :] + np.sqrt(1.0 - 0.84**2) * rng.standard_normal((50_000, 64))
    sim_p = float(np.mean(np.linalg.norm(z1, axis=1) > 10.0))
    assert 0.64 < exact_p < 0.66
    assert abs(exact_p - sim_p) < 0.01


def test_full_batch_polar_reg_and_ou_gmm_trainer_diagnostics(tmp_path: Path) -> None:
    """Full-batch PolarReg + ou_gmm training emits persist_ratio, eff_rank, and stress_rho."""
    reg = PolarRegLoss()
    assert reg.max_angular_samples == 2048
    u = torch.randn(32, 16, requires_grad=True)
    r_out = reg(u)
    assert torch.isfinite(r_out["loss"])
    r_out["loss"].backward()
    assert u.grad is not None and torch.isfinite(u.grad).all()

    args = build_parser().parse_args(
        [
            "--config",
            "configs/navl_aw_jepa_8m.yaml",
            "--preset",
            "tiny",
            "--regularizer",
            "polar_reg",
            "--transition-loss",
            "ou_gmm",
            "--batch-size",
            "8",
            "--synthetic-steps",
            "450",
            "--val-fraction",
            "0.20",
            "--test-fraction",
            "0.15",
            "--purge-bars",
            "72",
            "--max-steps",
            "3",
            "--eval-every",
            "2",
            "--log-every",
            "1",
            "--output-dir",
            str(tmp_path),
            "--cpu",
            "--no-compile",
        ]
    )
    summary = run_training(args)
    assert summary["status"] == "completed"
    assert summary["test_metrics"] is not None
    assert "persist_ratio" in summary["test_metrics"]
    assert "innov_eff_rank" in summary["test_metrics"]
    assert "stress_rho" in summary["test_metrics"]

    metrics_file = next(tmp_path.glob("*.metrics.jsonl"))
    rows = [json.loads(ln) for ln in metrics_file.read_text(encoding="utf-8").splitlines() if ln]
    train_rows = [r for r in rows if "step" in r and "event" not in r]
    val_rows = [r for r in rows if r.get("event") == "val_eval"]
    assert train_rows and "persist_ratio" in train_rows[-1] and "eff_rank" in train_rows[-1]
    assert val_rows and "val_persist_ratio" in val_rows[-1] and "val_stress_rho" in val_rows[-1]
