"""Physically grounded synthetic Rough-SSVI + Dealer Gamma-Liquidity dataset.

Generates strictly arbitrage-free 2D total implied variance surfaces coupled to
underlying spreads, OFI, realized volatility, and Gamma-Flip feedback cascades
so the full ~8M NAVL-AW-JEPA stack can be validated before pulling market archives.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.utils.data import Dataset

from fin_jepa.surface.no_arbitrage import SurfaceGrid


class SyntheticVolLiquidityDataset(Dataset[dict[str, Tensor]]):
    """Deterministic coupled Vol-Surface + Microstructure synthetic dataset."""

    def __init__(
        self,
        *,
        num_samples: int = 128,
        context_steps: int = 8,
        horizons: tuple[int, ...] = (1, 4, 15, 60),
        sub_steps: int = 32,
        grid: SurfaceGrid | None = None,
        mask_ratio: float = 0.55,
        seed: int = 13,
    ) -> None:
        super().__init__()
        self.num_samples = num_samples
        self.context_steps = context_steps
        self.horizons = horizons
        self.sub_steps = sub_steps
        self.grid = grid or SurfaceGrid()
        self.mask_ratio = mask_ratio
        self.seed = seed

        self.k_grid = self.grid.k_tensor()
        self.tau_grid = self.grid.tau_tensor()

        # Pre-generate one coupled latent physical path long enough for all samples + max horizon
        total_steps = num_samples + context_steps + max(horizons) + 4
        self._simulate_regime_series(total_steps)

    def _simulate_regime_series(self, total_steps: int) -> None:
        gen = torch.Generator().manual_seed(self.seed)
        # Multi-timescale Markovian lift mimicking rough vol H ~ 0.1 (4 geometric OU poles)
        poles = torch.tensor([0.008, 0.04, 0.18, 0.65])
        weights = torch.tensor([0.35, 0.30, 0.22, 0.13])

        y_modes = torch.zeros(4)
        gex_state = 0.4  # starts positive gamma (stabilizing)
        spot_vol = torch.zeros(total_steps)
        gex_series = torch.zeros(total_steps)
        spread_series = torch.zeros(total_steps)
        rho_series = torch.zeros(total_steps)
        eta_series = torch.zeros(total_steps)
        ofi_series = torch.zeros(total_steps)

        for t in range(total_steps):
            shock = float(torch.randn((), generator=gen).item())
            # Dealer GEX slowly drifts and crosses zero (Gamma Flip!)
            gex_state = 0.97 * gex_state + 0.08 * float(torch.randn((), generator=gen).item())
            gex_state = max(-0.85, min(0.85, gex_state))
            # Feedback amplification (1 + lambda * GEX)^(-1): explodes when GEX < 0
            kyle_lambda = 0.65
            amp = 1.0 / max(1.0 + kyle_lambda * gex_state, 0.28)

            y_modes = (1.0 - poles) * y_modes + 0.12 * amp * shock
            rough_log_vol = float((weights * y_modes).sum().item())
            sigma = 0.18 * math.exp(max(-0.9, min(1.2, rough_log_vol)))

            spot_vol[t] = sigma
            gex_series[t] = gex_state
            # Spread widens sharply under negative gamma + high vol
            spread_series[t] = 2.0e-4 * (sigma / 0.18) * (1.0 + max(-gex_state, 0.0) * 2.0)
            # Skew steepens negatively in negative-gamma stress
            rho_series[t] = max(-0.85, min(-0.15, -0.50 + 0.25 * gex_state))
            eta_series[t] = min(1.85 / (1.0 + abs(float(rho_series[t]))), 0.75 + 0.25 * (amp - 1.0))
            ofi_series[t] = shock * amp

        self.spot_vol = spot_vol
        self.gex_series = gex_series
        self.spread_series = spread_series
        self.rho_series = rho_series
        self.eta_series = eta_series
        self.ofi_series = ofi_series

    def _build_surface_step(self, t: int, gen: torch.Generator) -> Tensor:
        """Build 4-channel (N_k, N_tau) tensor at step t obeying Gatheral-Jacquier SSVI."""
        sigma = float(self.spot_vol[t].item())
        rho = float(self.rho_series[t].item())
        eta = float(self.eta_series[t].item())
        gex = float(self.gex_series[t].item())
        gamma = 0.35

        # Strictly increasing ATM total variance theta(tau) = sigma^2 * tau * (1 + term_bump)
        theta = (
            sigma * sigma * self.tau_grid * (1.0 + 0.15 * torch.sqrt(self.tau_grid))
        ).clamp_min(1e-5)
        theta_2d = theta.unsqueeze(0)  # (1, N_tau)
        phi = eta / (theta_2d.pow(gamma) * (1.0 + theta_2d).pow(1.0 - gamma))
        k_2d = self.k_grid.unsqueeze(1)  # (N_k, 1)
        phi_k = phi * k_2d
        w = (
            0.5
            * theta_2d
            * (1.0 + rho * phi_k + torch.sqrt((phi_k + rho).square() + (1.0 - rho * rho)))
        )

        # Channel 1: bid-ask IV spread (wider in OTM wings & negative gamma)
        ba_spread = (0.004 + 0.02 * k_2d.abs()) * (1.0 + max(-gex, 0.0)) * torch.ones_like(w)
        # Channel 2: signed option gamma-flow concentrated near ATM / short tenors
        atm_weight = torch.exp(-8.0 * k_2d.square()) * torch.exp(-3.0 * self.tau_grid.unsqueeze(0))
        signed_gex_map = gex * atm_weight + 0.05 * torch.randn(w.shape, generator=gen)
        # Channel 3: log OI density
        log_oi = torch.log1p(10.0 * atm_weight)
        return torch.stack((w, ba_spread, signed_gex_map, log_oi), dim=0)

    def _build_micro_step(self, t: int, gen: torch.Generator) -> Tensor:
        """Build (L_sub, 8) Kyle-Obizhaeva normalized sub-interval microstructure sequence."""
        sigma = float(self.spot_vol[t].item())
        spread = float(self.spread_series[t].item())
        gex = float(self.gex_series[t].item())
        ofi = float(self.ofi_series[t].item())

        noise = torch.randn((self.sub_steps, 8), generator=gen)
        # Channel 0: sub-step log returns driven by OFI + volatility
        ret = (0.001 * ofi + (sigma / math.sqrt(252.0 * 390.0)) * noise[:, 0]).cumsum(dim=0)
        signed_ofi = 0.7 * ofi + 0.3 * noise[:, 1]
        rel_spread = torch.full((self.sub_steps,), math.log(spread / 2.0e-4)) + 0.05 * noise[:, 2]
        depth_imb = torch.tanh(0.4 * signed_ofi + 0.2 * noise[:, 3])
        rv = torch.full((self.sub_steps,), math.log(sigma / 0.18)) + 0.05 * noise[:, 4]
        log_w = 0.5 * rv + 0.1 * noise[:, 5]
        gex_ch = torch.full((self.sub_steps,), gex) + 0.02 * noise[:, 6]
        stress = torch.relu(-gex_ch) * (1.0 + rv.abs()) + 0.05 * noise[:, 7]
        return torch.stack(
            (ret, signed_ofi, rel_spread, depth_imb, rv, log_w, gex_ch, stress), dim=-1
        )

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        gen = torch.Generator().manual_seed(self.seed * 100_003 + index)
        t0 = index
        t_end = t0 + self.context_steps

        ctx_surf = torch.stack([self._build_surface_step(t, gen) for t in range(t0, t_end)], dim=0)
        ctx_micro = torch.stack([self._build_micro_step(t, gen) for t in range(t0, t_end)], dim=0)

        # Random 2D surface patch mask (1 = observed, 0 = masked)
        vis_prob = 1.0 - self.mask_ratio
        surface_mask = (
            torch.rand((self.context_steps, self.grid.n_k, self.grid.n_tau), generator=gen)
            < vis_prob
        ).float()

        cur_t = t_end - 1
        fut_indices = [cur_t + h for h in self.horizons]
        fut_surf = torch.stack([self._build_surface_step(t, gen) for t in fut_indices], dim=0)
        fut_micro = torch.stack([self._build_micro_step(t, gen) for t in fut_indices], dim=0)

        # Future underlying liquidity targets: (log_rv_ratio, log_spread_ratio)
        cur_vol = self.spot_vol[cur_t].clamp_min(1e-6)
        cur_spd = self.spread_series[cur_t].clamp_min(1e-8)
        fut_liq = torch.stack(
            [
                torch.tensor(
                    [
                        math.log(float(self.spot_vol[t].item()) / float(cur_vol.item())),
                        math.log(float(self.spread_series[t].item()) / float(cur_spd.item())),
                    ],
                    dtype=torch.float32,
                )
                for t in fut_indices
            ],
            dim=0,
        )

        return {
            "context_surface": ctx_surf,
            "context_micro": ctx_micro,
            "surface_mask": surface_mask,
            "future_surface": fut_surf,
            "future_micro": fut_micro,
            "future_liquidity_targets": fut_liq,
        }
