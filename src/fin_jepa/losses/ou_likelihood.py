"""Closed-form coupled-OU mixture Gaussian likelihood, exact Gaussian AW_2, and stress law.

When the encoder targets stationary unit variance per coordinate and each Laplace-Lift expert
evolves a completely monotone decay kernel
    G_e(h) = sum_{k=1}^M w_{e,k} * exp(-alpha_{e,k} * h),   sum_k w_{e,k} = 1,
the joint conditional law of a stationary OU-superposition over horizons h_1 < ... < h_H is
exact in closed form:
    Cov_e(h_a, h_b) = G_e(|h_a - h_b|) - G_e(h_a) * G_e(h_b)   (provably SPD).

Key properties:
1. True cross-horizon correlation via an exact H x H (4 x 4) Cholesky factor tied directly
   to each expert's poles and weights (zero particle noise, zero k-NN curse of dimensionality);
2. True multimodality / bimodality: experts remain distinct Gaussian mixture components
   (logsumexp over regime paths) rather than being moment-matched into one blurred Gaussian;
3. The learned state-dependent mixture is scored by likelihood. No transport
   inequality for that mixture is assumed. The following diagnostics have
   separate Gaussian assumptions.
4. Exact closed-form Gaussian AW_2^2 (Gunasingam & Wong, arXiv:2404.06625) and exact
   noncentral chi-square stress-exceedance forecast law.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy import stats
from torch import Tensor, nn


def coupled_ou_conditional_cov(
    poles: Tensor,
    weights: Tensor,
    horizons: Tensor,
    *,
    jitter: float = 1e-4,
) -> Tensor:
    """Compute exact SPD conditional H x H covariance C[a, b] = G(|h_a - h_b|) - G(h_a) G(h_b).

    Args:
        poles: ``(..., M)`` strictly positive decay rates ``alpha_k > 0``.
        weights: ``(..., M)`` nonnegative simplex weights summing to 1.
        horizons: ``(H,)`` strictly positive forecast horizons ``h_1 < ... < h_H``.
        jitter: diagonal floor ensuring numerical positive definiteness under Cholesky.

    Returns:
        ``(..., H, H)`` FP32 symmetric positive-definite conditional covariance matrices.
    """
    with torch.autocast(device_type=poles.device.type, enabled=False):
        a = poles.float().clamp_min(1e-6)
        w = weights.float()
        w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        h = horizons.to(device=a.device, dtype=torch.float32)  # (H,)
        n_h = h.shape[0]

        # G(h_a) = sum_k w_k * exp(-alpha_k * h_a) -> (..., H)
        g_h = torch.sum(
            w.unsqueeze(-2) * torch.exp(-a.unsqueeze(-2) * h.view(*([1] * (a.ndim - 1)), n_h, 1)),
            dim=-1,
        )
        # |h_a - h_b| -> (H, H)
        dh = torch.abs(h.unsqueeze(1) - h.unsqueeze(0))
        g_diff = torch.sum(
            w.unsqueeze(-2).unsqueeze(-2)
            * torch.exp(
                -a.unsqueeze(-2).unsqueeze(-2) * dh.view(*([1] * (a.ndim - 1)), n_h, n_h, 1)
            ),
            dim=-1,
        )
        cov = g_diff - g_h.unsqueeze(-1) * g_h.unsqueeze(-2)
        cov = 0.5 * (cov + cov.transpose(-1, -2))
        eye = torch.eye(n_h, device=a.device, dtype=torch.float32)
        return cov + jitter * eye


def closed_form_gaussian_aw2_sq(
    mu_1: Tensor,
    chol_1: Tensor,
    mu_2: Tensor,
    chol_2: Tensor,
) -> Tensor:
    """Exact closed-form squared Adapted 2-Wasserstein distance between 1D-per-coord Gaussian paths.

    Implements Gunasingam & Wong (arXiv:2404.06625) for discrete-time Gaussian processes
    ``X = mu_1 + L_1 eps`` and ``Y = mu_2 + L_2 eta`` with lower-triangular Cholesky factors
    ``L_1, L_2`` of shape ``(..., H, H)`` (and optional coordinate scale factored in):
        AW_2^2 = ||mu_1 - mu_2||^2 + ||L_1||_F^2 + ||L_2||_F^2 - 2 * sum_t |<L_1[:, t], L_2[:, t]>|
    """
    with torch.autocast(device_type=mu_1.device.type, enabled=False):
        m1, m2 = mu_1.float(), mu_2.float()
        l1, l2 = chol_1.float(), chol_2.float()
        mean_sq = (m1 - m2).square().sum(dim=-1)
        norm1_sq = l1.square().sum(dim=(-2, -1))
        norm2_sq = l2.square().sum(dim=(-2, -1))
        # Inner product along row axis (-2) for each column t (-1), summed over t
        col_dots = (l1 * l2).sum(dim=-2).abs().sum(dim=-1)
        cov_term = (norm1_sq + norm2_sq - 2.0 * col_dots).clamp_min(0.0)
        return mean_sq + cov_term


def exact_stress_exceedance_prob(
    current_norm: float | np.ndarray,
    kernel_g: float | np.ndarray,
    threshold: float,
    dim: int,
) -> np.ndarray:
    """Exact P(||z_{t+h}|| > threshold | ||z_t||) under stationary OU-superposition Gaussian law.

    Because ``z_{t+h} | z_t ~ N(G(h) z_t, (1 - G(h)^2) I_d)``,
        ``||z_{t+h}||^2 / (1 - G(h)^2) ~ ncx2(df=d, nc = G(h)^2 ||z_t||^2 / (1 - G(h)^2))``.
    """
    z_n = np.asarray(current_norm, dtype=np.float64)
    g = np.clip(np.asarray(kernel_g, dtype=np.float64), 0.0, 1.0 - 1e-9)
    var = np.maximum(1.0 - g * g, 1e-12)
    nc = (g * z_n) ** 2 / var
    x = (float(threshold) ** 2) / var
    return np.asarray(stats.ncx2.sf(x, df=int(dim), nc=nc), dtype=np.float64)


class CoupledOUMixtureLoss(nn.Module):
    """Exact joint multi-horizon Gaussian mixture NLL tied to Laplace-Lift OU covariances.

    Preserves true multimodality across regime experts (one regime per H-step trajectory via
    ``logsumexp``) and exact cross-horizon correlation via 4x4 Cholesky solves in FP32.
    """

    def __init__(self, *, jitter: float = 1e-4, use_sparse_gates: bool = True) -> None:
        super().__init__()
        self.jitter = float(jitter)
        self.use_sparse_gates = bool(use_sparse_gates)

    def forward(
        self,
        expert_means: Tensor,
        expert_poles: Tensor,
        expert_weights: Tensor,
        router_gates: Tensor,
        horizons: Tensor,
        target_z: Tensor,
        *,
        expert_log_scale: Tensor | None = None,
        fixed_cov_h: Tensor | None = None,
        fixed_chol_h: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Evaluate exact joint multi-horizon mixture negative log-likelihood.

        Args:
            expert_means: ``(B, E, H, D)`` per-expert conditional means across horizons.
            expert_poles: ``(B, E, M)`` strictly positive decay poles ``alpha_{e,k}``.
            expert_weights: ``(B, E, M)`` simplex pole weights ``w_{e,k}``.
            router_gates: ``(B, E)`` routing mixture weights (sparse Top-K or dense softmax).
            horizons: ``(H,)`` positive forecast horizons.
            target_z: ``(B, H, D)`` stop-gradient target latents.
            expert_log_scale: optional ``(B, E, D)`` per-coordinate log-scale around unit variance.
            fixed_cov_h: optional frozen ``(H, H)`` SPD temporal covariance control.
            fixed_chol_h: optional Cholesky factor matching ``fixed_cov_h``.
        """
        with torch.autocast(device_type=expert_means.device.type, enabled=False):
            mu = expert_means.float()  # (B, E, H, D)
            tgt = target_z.detach().float()  # (B, H, D)
            gates = router_gates.float()  # (B, E)
            b, e_cnt, n_h, d = mu.shape

            # Exact H x H SPD conditional correlation/covariance per (B, E) from Laplace kernel,
            # or a frozen step-0 temporal covariance control when fixed_cov_h is supplied.
            if fixed_cov_h is not None:
                cov_base = fixed_cov_h.detach().to(device=mu.device, dtype=torch.float32)
                chol_base = (
                    fixed_chol_h.detach().to(device=mu.device, dtype=torch.float32)
                    if fixed_chol_h is not None
                    else torch.linalg.cholesky(cov_base)
                )
                cov_h = cov_base.view(1, 1, n_h, n_h).expand(b, e_cnt, n_h, n_h)
                chol_h = chol_base.view(1, 1, n_h, n_h).expand(b, e_cnt, n_h, n_h)
            else:
                cov_h = coupled_ou_conditional_cov(
                    expert_poles, expert_weights, horizons, jitter=self.jitter
                )  # (B, E, H, H)
                chol_h = torch.linalg.cholesky(cov_h)  # (B, E, H, H)

            # Optional per-coordinate scale multiplier (defaults to exact unit variance 1.0)
            if expert_log_scale is not None:
                log_s = expert_log_scale.float().clamp(-2.5, 1.5)  # (B, E, D)
                scale = torch.exp(log_s)  # (B, E, D)
            else:
                log_s = torch.zeros((b, e_cnt, d), device=mu.device, dtype=torch.float32)
                scale = torch.ones((b, e_cnt, d), device=mu.device, dtype=torch.float32)

            # Standardized residuals: (B, E, H, D)
            resid = (tgt.unsqueeze(1) - mu) / scale.unsqueeze(2)
            whitened = torch.linalg.solve_triangular(chol_h, resid, upper=False)  # (B, E, H, D)
            quad = whitened.square().sum(dim=(-2, -1))  # (B, E)

            # Exact log-det: sum_d log det(scale_d^2 * C_e) = D*log|C_e| + 2*H*sum_d log(scale_d)
            diag_l = torch.diagonal(chol_h, dim1=-2, dim2=-1).clamp_min(1e-8)  # (B, E, H)
            log_det_c = 2.0 * torch.log(diag_l).sum(dim=-1)  # (B, E)
            log_det_total = float(d) * log_det_c + 2.0 * float(n_h) * log_s.sum(dim=-1)  # (B, E)

            const = float(n_h * d) * math.log(2.0 * math.pi)
            log_p_expert = -0.5 * (const + log_det_total + quad)  # (B, E)

            # True Gaussian mixture over regime paths (preserves bimodality!)
            if self.use_sparse_gates:
                active = gates > 0.0
                safe_log_g = torch.log(gates.clamp_min(1e-12))
                masked_logits = torch.where(
                    active, safe_log_g + log_p_expert, torch.full_like(log_p_expert, -torch.inf)
                )
            else:
                masked_logits = torch.log(gates.clamp_min(1e-12)) + log_p_expert

            log_mix = torch.logsumexp(masked_logits, dim=-1)  # (B,)
            # Normalize per (horizon * dim) so loss scale stays O(1) independent of H and D
            nll = -(log_mix / float(n_h * d)).mean()

            # Compute mixture mean MSE diagnostic
            mix_mean = torch.sum(gates.unsqueeze(-1).unsqueeze(-1) * mu, dim=1)
            mse_metric = (mix_mean - tgt).square().mean().detach()

            # Total marginal variance includes dispersion of component means.
            marg_var = torch.diagonal(cov_h, dim1=-2, dim2=-1).unsqueeze(
                -1
            ) * scale.square().unsqueeze(2)
            mix_var = (
                gates[..., None, None] * (marg_var + (mu - mix_mean.unsqueeze(1)).square())
            ).sum(dim=1)
            mean_std = torch.sqrt(mix_var.clamp_min(1e-8)).mean().detach()

            return {
                "loss": nll,
                "nll_loss": nll.detach(),
                "mse_metric": mse_metric,
                "mean_pred_std": mean_std,
                "chol_h": chol_h.detach(),
                "cov_h": cov_h.detach(),
            }
