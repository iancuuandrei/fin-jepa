"""Regime-routed completely-monotone Laplace-Lift Rough SSM predictor for NAVL-AW-JEPA.

Implements:
- Bernstein-Widder Laplace Markovian lift G(dt) = sum_{k=1}^M w_k * exp(-alpha_k * dt)
  with alpha_k > 0 and w_k >= 0 (guaranteed complete monotonicity & Bochner PD);
- 4-Expert (configurable) Top-2 Regime-Routed Mixture-of-Experts with load balancing;
- Stationary-consistent conditional spread anchored to sqrt(1 - G(dt)^2) (compatible with
  unit-variance PolarReg latents, avoiding exploding sqrt(dt) variance);
- Full per-expert outputs (means, poles, simplex weights, per-coordinate log-scales) enabling
  exact multimodal Coupled-OU Gaussian mixture likelihood (CoupledOUMixtureLoss) without
  collapsing distinct regimes into a single blurred Gaussian;
- Critical slowing down diagnostic: effective minimum pole rate kappa_min(t) -> 0^+.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class LaplaceLiftExpert(nn.Module):
    """Single completely-monotone M-pole Laplace-lift continuous-time propagator expert."""

    base_poles: Tensor

    def __init__(self, d_lat: int, *, d_hidden: int = 256, n_poles: int = 16) -> None:
        super().__init__()
        self.d_lat = d_lat
        self.n_poles = n_poles
        # Log-spaced geometric base poles spanning fast (1 step) to slow (~500 steps) rough memory
        base_poles = torch.logspace(-2.7, 0.3, n_poles)
        self.register_buffer("base_poles", base_poles)

        self.pole_mod = nn.Sequential(
            nn.Linear(d_lat, d_hidden),
            nn.GELU(),
            nn.LayerNorm(d_hidden),
            nn.Linear(d_hidden, 2 * n_poles),
        )
        self.state_lift = nn.Linear(d_lat, n_poles * d_lat)
        drift_out = nn.Linear(d_hidden, 2 * d_lat)
        # Zero-init residual drift so step 0 starts cleanly on the exact OU persistence G(h) * z_t
        nn.init.zeros_(drift_out.weight)
        nn.init.zeros_(drift_out.bias)
        self.drift_head = nn.Sequential(
            nn.Linear(d_lat + n_poles, d_hidden),
            nn.GELU(),
            nn.LayerNorm(d_hidden),
            drift_out,
        )
        # Per-coordinate stationary scale parameter (initialized at 0 -> exact unit variance 1.0)
        self.log_scale = nn.Parameter(torch.zeros(d_lat))

    def forward(
        self,
        z_t: Tensor,
        horizons: Tensor,
    ) -> dict[str, Tensor]:
        """Propagate latent ``z_t`` (B, d_lat) across horizons ``horizons`` (H,).

        Returns dict with:
            pred_mean: ``(B, H, d_lat)``
            pred_log_std: ``(B, H, d_lat)`` (anchored on stationary sqrt(1 - G(h)^2))
            min_pole_rate: ``(B,)`` critical slowing down proxy min_k alpha_k(z_t) > 0
            kernel_values: ``(B, H)`` completely-monotone scalar propagator G(dt; z_t)
            poles: ``(B, M)`` strictly positive decay poles alpha_k(z_t)
            weights: ``(B, M)`` simplex spectral weights w_k(z_t)
            log_scale: ``(B, d_lat)`` stationary per-coordinate log-scale
        """
        b, d = z_t.shape
        h = horizons.shape[0]
        dt = horizons.to(device=z_t.device, dtype=torch.float32).view(1, h, 1)  # (1, H, 1)

        mod = self.pole_mod(z_t)  # (B, 2*M)
        pole_shift, weight_raw = mod.chunk(2, dim=-1)

        # Keep poles, weights, and exponential decay in FP32 for exact complete monotonicity
        with torch.autocast(device_type=z_t.device.type, enabled=False):
            poles = self.base_poles.to(device=z_t.device, dtype=torch.float32).unsqueeze(0) * (
                0.25 + F.softplus(pole_shift.float())
            )  # (B, M)
            weights = F.softmax(weight_raw.float(), dim=-1)  # (B, M), strictly >= 0, sum = 1
            exp_decay = torch.exp(-dt * poles.unsqueeze(1))  # (B, H, M)
            weighted_modes = exp_decay * weights.unsqueeze(1)  # (B, H, M)
            kernel_values = weighted_modes.sum(dim=-1)  # (B, H)
            ou_log_std = 0.5 * torch.log((1.0 - kernel_values.square()).clamp_min(1e-4)).unsqueeze(
                -1
            )  # (B, H, 1)

        # Propagate lifted spectral coordinates Y(alpha_k)
        lifted = self.state_lift(z_t).view(b, self.n_poles, d)  # (B, M, D)
        propagated = torch.einsum("bhm,bmd->bhd", weighted_modes.to(lifted.dtype), lifted)

        # Residual conditional mean & bounded modulation around exact stationary OU std
        head_in = torch.cat((propagated, weighted_modes.to(propagated.dtype)), dim=-1)
        delta_mean, raw_log_std = self.drift_head(head_in).chunk(2, dim=-1)
        pred_mean = kernel_values.to(z_t.dtype).unsqueeze(-1) * z_t.unsqueeze(1) + delta_mean
        pred_log_std = (ou_log_std + 0.5 * torch.tanh(raw_log_std.float())).clamp(-4.0, 1.5)
        min_pole_rate = poles.min(dim=-1).values
        log_scale = self.log_scale.float().unsqueeze(0).expand(b, d)
        return {
            "pred_mean": pred_mean,
            "pred_log_std": pred_log_std,
            "min_pole_rate": min_pole_rate,
            "kernel_values": kernel_values,
            "poles": poles,
            "weights": weights,
            "log_scale": log_scale,
        }


class LaplaceLiftMoEPredictor(nn.Module):
    """Top-K Regime-Routed MoE of completely-monotone Laplace-Lift SSM experts."""

    def __init__(
        self,
        d_lat: int,
        *,
        d_hidden: int = 256,
        n_poles: int = 16,
        n_experts: int = 4,
        top_k: int = 2,
    ) -> None:
        super().__init__()
        self.d_lat = d_lat
        self.n_experts = n_experts
        self.top_k = min(top_k, n_experts)
        self.router = nn.Sequential(
            nn.Linear(d_lat, d_hidden // 2),
            nn.GELU(),
            nn.Linear(d_hidden // 2, n_experts),
        )
        self.experts = nn.ModuleList(
            [LaplaceLiftExpert(d_lat, d_hidden=d_hidden, n_poles=n_poles) for _ in range(n_experts)]
        )

    def forward(self, z_t: Tensor, horizons: Tensor) -> dict[str, Tensor]:
        logits = self.router(z_t)  # (B, E)
        probs = F.softmax(logits.float(), dim=-1)

        # Top-K sparse regime routing with renormalized mixture weights
        top_vals, top_idx = torch.topk(probs, k=self.top_k, dim=-1)
        sparse_probs = torch.zeros_like(probs).scatter(-1, top_idx, top_vals)
        gates = sparse_probs / sparse_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        # Switch-Transformer load-balancing auxiliary loss preventing expert collapse
        expert_frac = (sparse_probs > 0).float().mean(dim=0) / self.top_k
        mean_prob = probs.mean(dim=0)
        balance_loss = float(self.n_experts) * torch.sum(expert_frac * mean_prob)

        exp_outs = [expert(z_t, horizons) for expert in self.experts]

        with torch.autocast(device_type=z_t.device.type, enabled=False):
            all_means = torch.stack([o["pred_mean"] for o in exp_outs], dim=1).float()  # (B,E,H,D)
            all_log_stds = torch.stack([o["pred_log_std"] for o in exp_outs], dim=1).float()
            all_vars = torch.exp(2.0 * all_log_stds)
            all_min_poles = torch.stack([o["min_pole_rate"] for o in exp_outs], dim=1).float()
            all_kernels = torch.stack([o["kernel_values"] for o in exp_outs], dim=1).float()
            all_poles = torch.stack([o["poles"] for o in exp_outs], dim=1).float()  # (B, E, M)
            all_weights = torch.stack([o["weights"] for o in exp_outs], dim=1).float()  # (B, E, M)
            all_log_scale = torch.stack(
                [o["log_scale"] for o in exp_outs], dim=1
            ).float()  # (B,E,D)
            gates_f = gates.float()
            probs_f = probs.float()

            g_view = gates_f.unsqueeze(-1).unsqueeze(-1)  # (B, E, 1, 1)
            mix_mean = torch.sum(g_view * all_means, dim=1)
            # Stabilized parallel-axis mixture variance = E[Var] + E[(mu_e - mix_mean)^2]
            diff_sq = (all_means - mix_mean.unsqueeze(1)).square()
            mix_var = torch.sum(g_view * (all_vars + diff_sq), dim=1).clamp_min(1e-6)
            mix_log_std = 0.5 * torch.log(mix_var)

            eff_min_pole = torch.sum(gates_f * all_min_poles, dim=1)
            eff_kernel = torch.sum(gates_f.unsqueeze(-1) * all_kernels, dim=1)

            # Router entropy measures regime uncertainty (high near Gamma Flips)
            router_entropy = -(probs_f * torch.log(probs_f.clamp_min(1e-8))).sum(dim=-1) / math.log(
                max(self.n_experts, 2)
            )

        return {
            "pred_mean": mix_mean,
            "pred_log_std": mix_log_std,
            "expert_means": all_means,
            "expert_poles": all_poles,
            "expert_weights": all_weights,
            "expert_log_scale": all_log_scale,
            "router_probs": probs_f,
            "router_gates": gates_f,
            "router_entropy": router_entropy,
            "balance_loss": balance_loss,
            "critical_slowing_rate": eff_min_pole,
            "propagator_kernel": eff_kernel,
        }
