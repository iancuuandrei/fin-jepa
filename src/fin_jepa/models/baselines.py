"""External domain baselines & controlled ablations for publishable NAVL-AW-JEPA benchmarking.

Implements 8 rigorous baselines sharing the exact same tensor inputs and evaluation contract:
1. ``StickyStrikePersistenceBaseline`` (0 params): exact carry-forward persistence over the
   context window with linear log-moneyness interpolation ONLY for cells never seen in context.
2. ``HARRVLinearSurfaceBaseline`` (classical econometrics, 0 GPU): authentic multi-scale
   Corsi HAR-RV & HAR-Spread (5m / 1h / 1d / 1w strictly causal rolling averages) + AR(1)
   mean-reverting log-variance fitted strictly on the purged Train split via ridge OLS.
3. ``PCASurfaceVARBaseline`` (Cont & da Fonseca factor model, 0 GPU): Top-K SVD PCA basis on
   log total variance + ridge-regularized horizon factor VAR(1) + Corsi HAR liquidity readout.
4. ``CalibratedSSVIBaseline`` (quant practitioner baseline, 0 GPU): point-in-time hard-valid
   Gatheral-Jacquier SSVI calibration (0.00% static arbitrage) + train-fitted AR(1) theta drift.
5. ``LightGBMTabularBaseline`` (strong nonlinear tabular GBDT, 0 GPU): multi-output LightGBM
   ensemble over 56 strictly causal features (Corsi HAR, masked PCA surface factors & momentum,
   ATM term slope, wing skew, masked Dealer GEX, and microstructure stats) with purged
   chronological early stopping inside Train, predicting residual PCA surface shifts & liquidity.
6. ``SupervisedSameBackboneBaseline`` (~9.72M params, exact controlled Ablation A4): identical
   WNO+SSM encoder, Laplace-Lift MoE predictor, Hard SSVI head, and liquidity head as
   ``NAVLAWJEPA``, trained purely supervised (NO EMA target, NO PolarReg, NO OU-GMM/AW2).
7. ``SupervisedTransformerBaseline`` (~9.68M params): parameter-matched Pre-LN dense MHSA
   Transformer with optional unconstrained MLP or Hard SSVI surface head.
8. ``UnconstrainedMLPJEPA`` (~9.76M params, Ablation A3): exact ``NAVLAWJEPA`` backbone with
   the Hard SSVI head replaced by an unconstrained positive MLP decoder (zero SSVI grad leak).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from fin_jepa.data.memmap_store import GPUResidentVolLiquidityBatcher
from fin_jepa.models.navl_aw_jepa import (
    MODEL_PRESETS,
    NAVLAWJEPA,
    ModelConfig,
    MultimodalEncoder,
)
from fin_jepa.models.predictor import LaplaceLiftMoEPredictor
from fin_jepa.surface.no_arbitrage import (
    HardESSVISurfaceHead,
    HardSSVISurfaceHead,
    SurfaceGrid,
    extract_causal_anchor_theta,
)


def _interpolate_unseen_strikes(
    cur_w: Tensor,
    seen: Tensor,
    k_grid: Tensor,
    default_w: Tensor,
) -> Tensor:
    """Fill ONLY cells with ``seen == False`` via linear interpolation along strike axis ``k``.

    Cells with ``seen == True`` are preserved bit-for-bit untouched.
    """
    b, n_k, n_tau = cur_w.shape
    device = cur_w.device
    k_vec = k_grid.to(device=device, dtype=torch.float32)

    left_val = torch.zeros_like(cur_w)
    left_k = torch.zeros_like(cur_w)
    has_left = torch.zeros((b, n_k, n_tau), device=device, dtype=torch.bool)

    run_v = torch.zeros((b, n_tau), device=device, dtype=torch.float32)
    run_k = torch.zeros((b, n_tau), device=device, dtype=torch.float32)
    run_ok = torch.zeros((b, n_tau), device=device, dtype=torch.bool)
    for ki in range(n_k):
        m = seen[:, ki, :]
        run_v = torch.where(m, cur_w[:, ki, :], run_v)
        run_k = torch.where(m, k_vec[ki], run_k)
        run_ok = run_ok | m
        left_val[:, ki, :] = run_v
        left_k[:, ki, :] = run_k
        has_left[:, ki, :] = run_ok

    right_val = torch.zeros_like(cur_w)
    right_k = torch.zeros_like(cur_w)
    has_right = torch.zeros((b, n_k, n_tau), device=device, dtype=torch.bool)

    run_v = torch.zeros((b, n_tau), device=device, dtype=torch.float32)
    run_k = torch.zeros((b, n_tau), device=device, dtype=torch.float32)
    run_ok = torch.zeros((b, n_tau), device=device, dtype=torch.bool)
    for ki in range(n_k - 1, -1, -1):
        m = seen[:, ki, :]
        run_v = torch.where(m, cur_w[:, ki, :], run_v)
        run_k = torch.where(m, k_vec[ki], run_k)
        run_ok = run_ok | m
        right_val[:, ki, :] = run_v
        right_k[:, ki, :] = run_k
        has_right[:, ki, :] = run_ok

    k_exp = k_vec.view(1, n_k, 1).expand(b, n_k, n_tau)
    denom = (right_k - left_k).clamp_min(1e-6)
    alpha = ((k_exp - left_k) / denom).clamp(0.0, 1.0)
    lin = left_val + alpha * (right_val - left_val)

    both = has_left & has_right
    only_l = has_left & (~has_right)
    only_r = (~has_left) & has_right
    filled = torch.where(both, lin, default_w)
    filled = torch.where(only_l, left_val, filled)
    filled = torch.where(only_r, right_val, filled)
    return torch.where(seen, cur_w, filled)


def compute_causal_har_features(
    batcher: GPUResidentVolLiquidityBatcher,
    origins_cpu: Tensor,
) -> Tensor:
    """Gather strictly-causal multi-scale Corsi HAR features at each origin's bar t in O(1).

    Reuses ``batcher.har_features_all`` (precomputed once with segment isolation and exact
    asset-aware trading-day windows: 288/2016 bars for 24/7 Crypto, 78/390 bars for US Equities)
    so training, validation, test, and hedging stay 100% bit-identical.
    """
    cur_idx = origins_cpu.long().to(device=batcher.device) + (batcher.context_steps - 1)
    return batcher.har_features_all[cur_idx]  # (B, 12)


class StickyStrikePersistenceBaseline(nn.Module):
    """Zero-parameter market-maker persistence floor with exact carry-forward over context."""

    def __init__(self, n_horizons: int = 4, grid: SurfaceGrid | None = None) -> None:
        super().__init__()
        self.n_horizons = int(n_horizons)
        self.grid = grid or SurfaceGrid()

    @torch.no_grad()
    def forward(
        self,
        context_surface: Tensor,
        context_micro: Tensor,
        *,
        surface_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        del context_micro
        w_seq = context_surface[:, :, 0].float()  # (B, T_ctx, N_k, N_tau)
        obs = (w_seq > 1e-6) if surface_mask is None else (surface_mask > 0.5) & (w_seq > 1e-6)

        b, t_ctx, n_k, n_tau = w_seq.shape
        tau = self.grid.tau_tensor(device=w_seq.device, dtype=torch.float32)
        k_grid = self.grid.k_tensor(device=w_seq.device, dtype=torch.float32)
        # Carry forward each strike-tenor cell's most recent observed variance without overwriting
        cur_w = torch.zeros((b, n_k, n_tau), device=w_seq.device, dtype=torch.float32)
        seen = torch.zeros((b, n_k, n_tau), device=w_seq.device, dtype=torch.bool)
        for ti in range(t_ctx):
            step_w = w_seq[:, ti]
            step_obs = obs[:, ti]
            cur_w = torch.where(step_obs, step_w, cur_w)
            seen = seen | step_obs

        # Build asset-scale-adaptive tenor fallback from nearest-to-ATM observed strike per tenor
        k_dist = k_grid.abs().view(1, n_k, 1).expand(b, n_k, n_tau)
        masked_dist = torch.where(seen, k_dist, torch.full_like(k_dist, 1e6))
        best_k = torch.argmin(masked_dist, dim=1, keepdim=True)  # (B, 1, N_tau)
        tenor_mean_w = torch.gather(cur_w, dim=1, index=best_k).squeeze(1)  # (B, N_tau)
        any_tenor = seen.any(dim=1)  # (B, N_tau)
        iv2 = (tenor_mean_w / tau.view(1, n_tau).clamp_min(1e-8)).clamp(1e-4, 25.0)
        left_v = torch.zeros_like(iv2)
        left_t = torch.zeros_like(iv2)
        has_l = torch.zeros((b, n_tau), device=w_seq.device, dtype=torch.bool)
        rv = torch.zeros((b,), device=w_seq.device, dtype=torch.float32)
        rt = torch.zeros((b,), device=w_seq.device, dtype=torch.float32)
        rok = torch.zeros((b,), device=w_seq.device, dtype=torch.bool)
        for j in range(n_tau):
            m_t = any_tenor[:, j]
            rv = torch.where(m_t, iv2[:, j], rv)
            rt = torch.where(m_t, tau[j].expand(b), rt)
            rok = rok | m_t
            left_v[:, j] = rv
            left_t[:, j] = rt
            has_l[:, j] = rok
        right_v = torch.zeros_like(iv2)
        right_t = torch.zeros_like(iv2)
        has_r = torch.zeros((b, n_tau), device=w_seq.device, dtype=torch.bool)
        rv = torch.zeros((b,), device=w_seq.device, dtype=torch.float32)
        rt = torch.zeros((b,), device=w_seq.device, dtype=torch.float32)
        rok = torch.zeros((b,), device=w_seq.device, dtype=torch.bool)
        for j in range(n_tau - 1, -1, -1):
            m_t = any_tenor[:, j]
            rv = torch.where(m_t, iv2[:, j], rv)
            rt = torch.where(m_t, tau[j].expand(b), rt)
            rok = rok | m_t
            right_v[:, j] = rv
            right_t[:, j] = rt
            has_r[:, j] = rok
        tau_exp = tau.view(1, n_tau).expand(b, n_tau)
        alpha_t = ((tau_exp - left_t) / (right_t - left_t).clamp_min(1e-8)).clamp(0.0, 1.0)
        lin_t = left_v + alpha_t * (right_v - left_v)
        fb_iv2 = torch.where(has_l & has_r, lin_t, torch.full_like(iv2, 0.25**2))
        fb_iv2 = torch.where(has_l & (~has_r), left_v, fb_iv2)
        fb_iv2 = torch.where((~has_l) & has_r, right_v, fb_iv2)
        adaptive_default_w = (
            (torch.where(any_tenor, iv2, fb_iv2) * tau_exp)
            .clamp(1e-7, 20.0)
            .unsqueeze(1)
            .expand(b, n_k, n_tau)
        )

        # Interpolate along log-moneyness k ONLY for cells never observed across all T_ctx bars
        w_ctx_hat = _interpolate_unseen_strikes(cur_w, seen, k_grid, adaptive_default_w).clamp_min(
            1e-7
        )
        w_fut_hat = w_ctx_hat.unsqueeze(1).expand(b, self.n_horizons, n_k, n_tau).contiguous()
        liq_pred = torch.zeros((b, self.n_horizons, 2), device=w_seq.device, dtype=torch.float32)
        return {
            "w_ctx_hat": w_ctx_hat,
            "w_fut_hat": w_fut_hat,
            "liquidity_pred": liq_pred,
        }


class HARRVLinearSurfaceBaseline(nn.Module):
    """Authentic Corsi HAR-RV/HAR-Spread (5m/1h/1d/1w) + AR(1) mean-reverting log-variance."""

    liq_weights: Tensor  # (12, H, 2)
    ar_slope: Tensor  # (H, N_tau)
    ar_intercept: Tensor  # (H, N_tau)

    def __init__(
        self,
        n_horizons: int = 4,
        grid: SurfaceGrid | None = None,
        *,
        ridge_alpha: float = 1e-2,
    ) -> None:
        super().__init__()
        self.n_horizons = int(n_horizons)
        self.grid = grid or SurfaceGrid()
        self.ridge_alpha = float(ridge_alpha)
        self.sticky = StickyStrikePersistenceBaseline(n_horizons=n_horizons, grid=self.grid)
        self.register_buffer("liq_weights", torch.zeros(12, self.n_horizons, 2))
        self.register_buffer("ar_slope", torch.ones(self.n_horizons, self.grid.n_tau))
        self.register_buffer("ar_intercept", torch.zeros(self.n_horizons, self.grid.n_tau))

    @staticmethod
    def _fallback_context_features(context_micro: Tensor) -> Tensor:
        """Fallback 12-dim HAR-style features when called standalone without batcher history."""
        m = context_micro.float()
        b = m.shape[0]
        bar_mean = m.mean(dim=2)  # (B, T_ctx, 8)
        cur = bar_mean[:, -1]
        short_avg = bar_mean[:, -min(3, bar_mean.shape[1]) :].mean(dim=1)
        mid_avg = bar_mean[:, -min(6, bar_mean.shape[1]) :].mean(dim=1)
        long_avg = bar_mean.mean(dim=1)
        return torch.stack(
            (
                torch.ones(b, device=m.device),
                cur[:, 4],
                short_avg[:, 4],
                mid_avg[:, 4],
                long_avg[:, 4],
                cur[:, 2],
                short_avg[:, 2],
                mid_avg[:, 2],
                long_avg[:, 2],
                cur[:, 1],
                cur[:, 6],
                cur[:, 7],
            ),
            dim=-1,
        )

    @staticmethod
    def _fit_ridge_liquidity(
        x: Tensor, y: Tensor, *, n_horizons: int, ridge_alpha: float
    ) -> Tensor:
        xd = x.cpu().double()
        yd = y.cpu().double()
        n_f = xd.shape[1]
        reg_eye = ridge_alpha * float(xd.shape[0]) * torch.eye(n_f, dtype=torch.float64)
        reg_eye[0, 0] = 1e-6  # Do not shrink intercept
        xtx = xd.T @ xd + reg_eye
        w_liq = torch.zeros((n_f, n_horizons, 2), dtype=torch.float64)
        for hi in range(n_horizons):
            w_liq[:, hi, :] = torch.linalg.solve(xtx, xd.T @ yd[:, hi, :])
        return w_liq.float()

    @torch.no_grad()
    def fit_from_batcher(
        self,
        train_batcher: GPUResidentVolLiquidityBatcher,
        *,
        num_samples: int = 8192,
        seed: int = 13,
    ) -> HARRVLinearSurfaceBaseline:
        """Fit multi-scale Corsi HAR liquidity weights & AR(1) log-w strictly on Train split."""
        gen = torch.Generator(device="cpu").manual_seed(seed)
        n_orig = train_batcher.valid_origins
        n_take = min(int(num_samples), max(n_orig, 1))
        slot = torch.randint(0, n_orig, (n_take,), generator=gen)
        origins_cpu = train_batcher.valid_origin_indices_cpu[slot]

        origins = origins_cpu.to(device=train_batcher.device)
        ctx_idx = origins.unsqueeze(1) + train_batcher.ctx_offsets.unsqueeze(0)
        fut_idx = origins.unsqueeze(1) + train_batcher.fut_offsets.unsqueeze(0)
        cur_idx = origins + (train_batcher.context_steps - 1)

        ctx_surf = train_batcher.surfaces[ctx_idx]
        ctx_obs = train_batcher.observed_mask[ctx_idx]
        ctx_micro = train_batcher.micro[ctx_idx]
        fut_surf = train_batcher.surfaces[fut_idx]

        mask_gen = torch.Generator(device=train_batcher.device).manual_seed(seed + 19)
        rand_keep = (
            torch.rand(ctx_obs.shape, device=train_batcher.device, generator=mask_gen)
            < (1.0 - train_batcher.mask_ratio)
        ).to(train_batcher.dtype)
        surface_mask = ctx_obs * rand_keep

        log_rv_t = torch.log(
            train_batcher.spot_vol[fut_idx] / train_batcher.spot_vol[cur_idx].unsqueeze(1)
        )
        log_spd_t = torch.log(
            train_batcher.spreads[fut_idx] / train_batcher.spreads[cur_idx].unsqueeze(1)
        )
        fut_liq = torch.stack((log_rv_t, log_spd_t), dim=-1)

        har_x = compute_causal_har_features(train_batcher, origins_cpu)
        w_liq = self._fit_ridge_liquidity(
            har_x, fut_liq, n_horizons=self.n_horizons, ridge_alpha=self.ridge_alpha
        )
        self.liq_weights.copy_(w_liq.to(self.liq_weights.device))

        w_cur = self.sticky(ctx_surf, ctx_micro, surface_mask=surface_mask)["w_ctx_hat"].cpu()
        w_fut = fut_surf[:, :, 0].cpu().float()

        slopes = torch.ones((self.n_horizons, self.grid.n_tau), dtype=torch.float32)
        intercepts = torch.zeros((self.n_horizons, self.grid.n_tau), dtype=torch.float32)
        log_cur = torch.log(w_cur.clamp_min(1e-7))
        for hi in range(self.n_horizons):
            fut_h = w_fut[:, hi]
            obs_h = fut_h > 1e-6
            log_fut_h = torch.log(fut_h.clamp_min(1e-7))
            for ti in range(self.grid.n_tau):
                m_ti = obs_h[:, :, ti]
                if int(m_ti.sum().item()) < 16:
                    continue
                xc = log_cur[:, :, ti][m_ti].double()
                yf = log_fut_h[:, :, ti][m_ti].double()
                xm = xc.mean()
                ym = yf.mean()
                var_x = float(((xc - xm) ** 2).mean().item())
                if var_x > 1e-8:
                    cov_xy = float(((xc - xm) * (yf - ym)).mean().item())
                    beta = max(0.0, min(1.0, cov_xy / (var_x + self.ridge_alpha)))
                    alpha = float(ym.item()) - beta * float(xm.item())
                    slopes[hi, ti] = beta
                    intercepts[hi, ti] = alpha
        self.ar_slope.copy_(slopes.to(self.ar_slope.device))
        self.ar_intercept.copy_(intercepts.to(self.ar_intercept.device))
        return self

    @torch.no_grad()
    def forward(
        self,
        context_surface: Tensor,
        context_micro: Tensor,
        *,
        surface_mask: Tensor | None = None,
        har_features: Tensor | None = None,
    ) -> dict[str, Tensor]:
        base = self.sticky(context_surface, context_micro, surface_mask=surface_mask)
        w_ctx_hat = base["w_ctx_hat"]
        log_cur = torch.log(w_ctx_hat.clamp_min(1e-7)).unsqueeze(1)
        slope = self.ar_slope.view(1, self.n_horizons, 1, self.grid.n_tau)
        inter = self.ar_intercept.view(1, self.n_horizons, 1, self.grid.n_tau)
        log_fut = (slope * log_cur + inter).clamp(-16.0, 4.0)
        w_fut_hat = torch.exp(log_fut).clamp_min(1e-7)

        feats = (
            har_features.float()
            if har_features is not None
            else self._fallback_context_features(context_micro)
        )
        liq_pred = torch.einsum("bf,fhc->bhc", feats, self.liq_weights.float())
        return {
            "w_ctx_hat": w_ctx_hat,
            "w_fut_hat": w_fut_hat,
            "liquidity_pred": liq_pred,
        }


class PCASurfaceVARBaseline(nn.Module):
    """Cont & da Fonseca (2002) factor PCA + horizon VAR(1) implied variance surface model."""

    pca_mean: Tensor  # (N_k * N_tau,)
    pca_components: Tensor  # (K, N_k * N_tau)
    var_weights: Tensor  # (K + 1, H, K)
    liq_weights: Tensor  # (12, H, 2)

    def __init__(
        self,
        n_horizons: int = 4,
        n_factors: int = 4,
        grid: SurfaceGrid | None = None,
        *,
        ridge_alpha: float = 1e-2,
    ) -> None:
        super().__init__()
        self.n_horizons = int(n_horizons)
        self.n_factors = int(n_factors)
        self.grid = grid or SurfaceGrid()
        self.ridge_alpha = float(ridge_alpha)
        self.sticky = StickyStrikePersistenceBaseline(n_horizons=n_horizons, grid=self.grid)
        flat_dim = self.grid.n_k * self.grid.n_tau
        self.register_buffer("pca_mean", torch.zeros(flat_dim))
        self.register_buffer("pca_components", torch.eye(self.n_factors, flat_dim))
        self.register_buffer(
            "var_weights", torch.zeros(self.n_factors + 1, self.n_horizons, self.n_factors)
        )
        self.register_buffer("liq_weights", torch.zeros(12, self.n_horizons, 2))

    @torch.no_grad()
    def fit_from_batcher(
        self,
        train_batcher: GPUResidentVolLiquidityBatcher,
        *,
        num_samples: int = 8192,
        seed: int = 13,
    ) -> PCASurfaceVARBaseline:
        """Fit Top-K PCA basis + horizon VAR(1) + Corsi HAR liquidity strictly on Train split."""
        gen = torch.Generator(device="cpu").manual_seed(seed + 3)
        n_orig = train_batcher.valid_origins
        n_take = min(int(num_samples), max(n_orig, 1))
        slot = torch.randint(0, n_orig, (n_take,), generator=gen)
        origins_cpu = train_batcher.valid_origin_indices_cpu[slot]

        origins = origins_cpu.to(device=train_batcher.device)
        ctx_idx = origins.unsqueeze(1) + train_batcher.ctx_offsets.unsqueeze(0)
        fut_idx = origins.unsqueeze(1) + train_batcher.fut_offsets.unsqueeze(0)
        cur_idx = origins + (train_batcher.context_steps - 1)

        ctx_surf = train_batcher.surfaces[ctx_idx]
        ctx_obs = train_batcher.observed_mask[ctx_idx]
        ctx_micro = train_batcher.micro[ctx_idx]
        fut_surf = train_batcher.surfaces[fut_idx]

        mask_gen = torch.Generator(device=train_batcher.device).manual_seed(seed + 29)
        rand_keep = (
            torch.rand(ctx_obs.shape, device=train_batcher.device, generator=mask_gen)
            < (1.0 - train_batcher.mask_ratio)
        ).to(train_batcher.dtype)
        surface_mask = ctx_obs * rand_keep

        # Fit PCA on carry-forward log-variance surfaces
        w_cur = self.sticky(ctx_surf, ctx_micro, surface_mask=surface_mask)["w_ctx_hat"].cpu()
        log_cur_flat = torch.log(w_cur.clamp_min(1e-7)).flatten(1).double()  # (N, M)
        mean_vec = log_cur_flat.mean(dim=0)
        centered = log_cur_flat - mean_vec
        _, _, vh = torch.linalg.svd(centered, full_matrices=False)
        k_eff = min(self.n_factors, vh.shape[0])
        comps = torch.zeros((self.n_factors, log_cur_flat.shape[1]), dtype=torch.float64)
        comps[:k_eff] = vh[:k_eff]

        f_cur = centered @ comps.T  # (N, K)
        x_var = torch.cat((torch.ones((n_take, 1), dtype=torch.float64), f_cur), dim=-1)  # (N, K+1)
        reg = self.ridge_alpha * float(n_take) * torch.eye(self.n_factors + 1, dtype=torch.float64)
        reg[0, 0] = 1e-6
        xtx = x_var.T @ x_var + reg

        # Fit horizon VAR(1) on future carry-forward/observed log-variance projections
        w_fut_all = fut_surf[:, :, 0].cpu().float()
        var_w = torch.zeros(
            (self.n_factors + 1, self.n_horizons, self.n_factors), dtype=torch.float64
        )
        for hi in range(self.n_horizons):
            wf = w_fut_all[:, hi]
            # Replace unobserved cells in target with current carry-forward so projection is clean
            wf_filled = torch.where(wf > 1e-6, wf, w_cur)
            log_fut_flat = torch.log(wf_filled.clamp_min(1e-7)).flatten(1).double()
            f_fut = (log_fut_flat - mean_vec) @ comps.T  # (N, K)
            var_w[:, hi, :] = torch.linalg.solve(xtx, x_var.T @ f_fut)

        self.pca_mean.copy_(mean_vec.float().to(self.pca_mean.device))
        self.pca_components.copy_(comps.float().to(self.pca_components.device))
        self.var_weights.copy_(var_w.float().to(self.var_weights.device))

        # Fit Corsi HAR liquidity head
        log_rv_t = torch.log(
            train_batcher.spot_vol[fut_idx] / train_batcher.spot_vol[cur_idx].unsqueeze(1)
        )
        log_spd_t = torch.log(
            train_batcher.spreads[fut_idx] / train_batcher.spreads[cur_idx].unsqueeze(1)
        )
        fut_liq = torch.stack((log_rv_t, log_spd_t), dim=-1)
        har_x = compute_causal_har_features(train_batcher, origins_cpu)
        w_liq = HARRVLinearSurfaceBaseline._fit_ridge_liquidity(
            har_x, fut_liq, n_horizons=self.n_horizons, ridge_alpha=self.ridge_alpha
        )
        self.liq_weights.copy_(w_liq.to(self.liq_weights.device))
        return self

    @torch.no_grad()
    def forward(
        self,
        context_surface: Tensor,
        context_micro: Tensor,
        *,
        surface_mask: Tensor | None = None,
        har_features: Tensor | None = None,
    ) -> dict[str, Tensor]:
        base = self.sticky(context_surface, context_micro, surface_mask=surface_mask)
        w_cur = base["w_ctx_hat"]
        b, n_k, n_tau = w_cur.shape
        log_cur_flat = torch.log(w_cur.clamp_min(1e-7)).flatten(1)  # (B, M)
        f_cur = (log_cur_flat - self.pca_mean) @ self.pca_components.T  # (B, K)

        # Reconstruct current surface via PCA projection
        log_ctx_rec = (self.pca_mean + f_cur @ self.pca_components).clamp(-16.0, 4.0)
        w_ctx_hat = torch.exp(log_ctx_rec).view(b, n_k, n_tau).clamp_min(1e-7)

        x_var = torch.cat((torch.ones((b, 1), device=w_cur.device), f_cur), dim=-1)
        f_fut = torch.einsum("bp,phk->bhk", x_var, self.var_weights)  # (B, H, K)
        log_fut_rec = (
            self.pca_mean.view(1, 1, -1) + torch.einsum("bhk,km->bhm", f_fut, self.pca_components)
        ).clamp(-16.0, 4.0)
        w_fut_hat = torch.exp(log_fut_rec).view(b, self.n_horizons, n_k, n_tau).clamp_min(1e-7)

        feats = (
            har_features.float()
            if har_features is not None
            else HARRVLinearSurfaceBaseline._fallback_context_features(context_micro)
        )
        liq_pred = torch.einsum("bf,fhc->bhc", feats, self.liq_weights.float())
        return {
            "w_ctx_hat": w_ctx_hat,
            "w_fut_hat": w_fut_hat,
            "liquidity_pred": liq_pred,
        }


class CalibratedSSVIBaseline(nn.Module):
    """Point-in-time Gatheral-Jacquier SSVI calibration (0.00% static arb) + AR(1) theta drift."""

    cand_rho: Tensor  # (C,)
    cand_gamma: Tensor  # (C,)
    cand_eta: Tensor  # (C,)
    ar_slope: Tensor  # (H, N_tau)
    ar_intercept: Tensor  # (H, N_tau)
    liq_weights: Tensor  # (12, H, 2)

    def __init__(
        self,
        n_horizons: int = 4,
        grid: SurfaceGrid | None = None,
        *,
        ridge_alpha: float = 1e-2,
    ) -> None:
        super().__init__()
        self.n_horizons = int(n_horizons)
        self.grid = grid or SurfaceGrid()
        self.ridge_alpha = float(ridge_alpha)
        self.sticky = StickyStrikePersistenceBaseline(n_horizons=n_horizons, grid=self.grid)

        # Build 75 strictly arbitrage-free Gatheral-Jacquier (rho, gamma, eta) candidates
        rhos: list[float] = []
        gammas: list[float] = []
        etas: list[float] = []
        for r in (-0.75, -0.50, -0.25, 0.0, 0.25):
            eta_max = 1.96 / (1.0 + abs(r))
            for g in (0.15, 0.30, 0.45):
                for frac in (0.12, 0.32, 0.52, 0.72, 0.92):
                    rhos.append(r)
                    gammas.append(g)
                    etas.append(frac * eta_max)
        self.register_buffer("cand_rho", torch.tensor(rhos, dtype=torch.float32))
        self.register_buffer("cand_gamma", torch.tensor(gammas, dtype=torch.float32))
        self.register_buffer("cand_eta", torch.tensor(etas, dtype=torch.float32))
        self.register_buffer("ar_slope", torch.ones(self.n_horizons, self.grid.n_tau))
        self.register_buffer("ar_intercept", torch.zeros(self.n_horizons, self.grid.n_tau))
        self.register_buffer("liq_weights", torch.zeros(12, self.n_horizons, 2))

    def _eval_ssvi(self, theta: Tensor, rho: Tensor, gamma: Tensor, eta: Tensor) -> Tensor:
        """Evaluate Gatheral-Jacquier SSVI for arbitrary batch shapes ``(..., N_tau)``."""
        th = theta.unsqueeze(-2)  # (..., 1, N_tau)
        r = rho.unsqueeze(-1).unsqueeze(-1)
        g = gamma.unsqueeze(-1).unsqueeze(-1)
        e = eta.unsqueeze(-1).unsqueeze(-1)
        phi = e / (th.pow(g) * (1.0 + th).pow(1.0 - g))
        k = self.grid.k_tensor(device=theta.device, dtype=torch.float32).view(
            *([1] * (theta.ndim - 1)), -1, 1
        )
        phi_k = phi * k
        rad = (phi_k + r).square() + (1.0 - r.square()).clamp_min(1e-6)
        return (0.5 * th * (1.0 + r * phi_k + torch.sqrt(rad))).clamp_min(1e-7)

    @staticmethod
    def _enforce_monotone_theta(theta: Tensor) -> Tensor:
        """Project ATM total variance curve ``(..., N_tau)`` to strictly non-decreasing > 0."""
        pos = theta.clamp_min(1e-6)
        mono, _ = torch.cummax(pos, dim=-1)
        # Add tiny positive epsilon ramp so calendar slope is strictly >= 0 in FP32
        ramp = torch.arange(theta.shape[-1], device=theta.device, dtype=torch.float32) * 1e-6
        return mono + ramp

    def _calibrate_batch(self, w_carry: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Calibrate strictly arbitrage-free (theta, rho, gamma, eta) to carry-forward surface."""
        b, n_k, n_tau = w_carry.shape
        k_grid = self.grid.k_tensor(device=w_carry.device, dtype=torch.float32)
        atm_idx = int(torch.argmin(k_grid.abs()).item())
        theta_raw = w_carry[:, atm_idx, :].clamp_min(1e-6)  # (B, N_tau)
        theta = self._enforce_monotone_theta(theta_raw)

        c_cnt = int(self.cand_rho.numel())
        th_exp = theta.unsqueeze(1).expand(b, c_cnt, n_tau)  # (B, C, N_tau)
        r_exp = self.cand_rho.view(1, c_cnt).expand(b, c_cnt)
        g_exp = self.cand_gamma.view(1, c_cnt).expand(b, c_cnt)
        e_exp = self.cand_eta.view(1, c_cnt).expand(b, c_cnt)

        w_cand = self._eval_ssvi(th_exp, r_exp, g_exp, e_exp)  # (B, C, N_k, N_tau)
        log_tgt = torch.log(w_carry.clamp_min(1e-7)).unsqueeze(1)
        err = (torch.log(w_cand) - log_tgt).square().mean(dim=(-2, -1))  # (B, C)
        best_c = torch.argmin(err, dim=-1)  # (B,)
        return theta, self.cand_rho[best_c], self.cand_gamma[best_c], self.cand_eta[best_c]

    @torch.no_grad()
    def fit_from_batcher(
        self,
        train_batcher: GPUResidentVolLiquidityBatcher,
        *,
        num_samples: int = 8192,
        seed: int = 13,
    ) -> CalibratedSSVIBaseline:
        """Fit AR(1) ATM theta mean-reversion and Corsi HAR liquidity weights on Train split."""
        har = HARRVLinearSurfaceBaseline(
            n_horizons=self.n_horizons, grid=self.grid, ridge_alpha=self.ridge_alpha
        ).to(self.ar_slope.device)
        har.fit_from_batcher(train_batcher, num_samples=num_samples, seed=seed + 7)
        self.ar_slope.copy_(har.ar_slope)
        self.ar_intercept.copy_(har.ar_intercept)
        self.liq_weights.copy_(har.liq_weights)
        return self

    @torch.no_grad()
    def forward(
        self,
        context_surface: Tensor,
        context_micro: Tensor,
        *,
        surface_mask: Tensor | None = None,
        har_features: Tensor | None = None,
    ) -> dict[str, Tensor]:
        base = self.sticky(context_surface, context_micro, surface_mask=surface_mask)
        w_carry = base["w_ctx_hat"]  # (B, N_k, N_tau)
        theta, rho, gamma, eta = self._calibrate_batch(w_carry)
        w_ctx_hat = self._eval_ssvi(theta, rho, gamma, eta)

        # Evolve ATM theta(tau) via train-fitted AR(1), re-enforcing calendar monotonicity
        log_th = torch.log(theta.clamp_min(1e-7)).unsqueeze(1)  # (B, 1, N_tau)
        log_th_fut = (self.ar_slope.unsqueeze(0) * log_th + self.ar_intercept.unsqueeze(0)).clamp(
            -16.0, 4.0
        )
        theta_fut = self._enforce_monotone_theta(torch.exp(log_th_fut))  # (B, H, N_tau)
        r_fut = rho.unsqueeze(1).expand(-1, self.n_horizons)
        g_fut = gamma.unsqueeze(1).expand(-1, self.n_horizons)
        e_fut = eta.unsqueeze(1).expand(-1, self.n_horizons)
        w_fut_hat = self._eval_ssvi(theta_fut, r_fut, g_fut, e_fut)

        feats = (
            har_features.float()
            if har_features is not None
            else HARRVLinearSurfaceBaseline._fallback_context_features(context_micro)
        )
        liq_pred = torch.einsum("bf,fhc->bhc", feats, self.liq_weights.float())
        return {
            "w_ctx_hat": w_ctx_hat,
            "w_fut_hat": w_fut_hat,
            "liquidity_pred": liq_pred,
        }


class LightGBMTabularBaseline(nn.Module):
    """Strong nonlinear tabular GBDT baseline (LightGBM) over strictly causal domain features.

    Extracts 56 strictly causal, zero-mask-leakage tabular features per window:
    - 11 Corsi HAR multi-scale features (5m/1h/1d/1w RV & spread, signed flow, GEX, spot ret);
    - 6 current SVD PCA factors of masked carry-forward log total variance + 6 context-momentum
      deltas across the context window;
    - 5 surface geometry summaries (ATM short/mid/long log-w, term slope, wing skew) + 1 mask
      coverage fraction + 3 strictly masked Dealer GEX summaries (last mean, ctx mean, ctx std);
    - 24 microstructure context summaries (last-bar mean, last-bar std, and last-minus-ctx mean
      across all 8 order-flow channels).

    Fits 4*K LightGBM boosters predicting residual PCA surface innovations ``Delta f_{t+h}``
    (preserving exact observed strikes while applying nonlinear multi-horizon surface shifts) and
    4*2 LightGBM boosters predicting future log realized-vol and spread shocks, using a purged
    chronological 85/15 internal Train split for early stopping (zero Val/Test leakage).
    """

    pca_mean: Tensor  # (N_k * N_tau,)
    pca_components: Tensor  # (K, N_k * N_tau)

    def __init__(
        self,
        n_horizons: int = 4,
        n_factors: int = 6,
        grid: SurfaceGrid | None = None,
        *,
        num_boost_round: int = 300,
        early_stopping_rounds: int = 25,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        n_jobs: int = -1,
    ) -> None:
        super().__init__()
        self.n_horizons = int(n_horizons)
        self.n_factors = int(n_factors)
        self.grid = grid or SurfaceGrid()
        self.num_boost_round = int(num_boost_round)
        self.early_stopping_rounds = int(early_stopping_rounds)
        self.learning_rate = float(learning_rate)
        self.num_leaves = int(num_leaves)
        self.n_jobs = int(n_jobs)
        self.sticky = StickyStrikePersistenceBaseline(n_horizons=n_horizons, grid=self.grid)
        flat_dim = self.grid.n_k * self.grid.n_tau
        self.register_buffer("pca_mean", torch.zeros(flat_dim))
        self.register_buffer("pca_components", torch.eye(self.n_factors, flat_dim))
        self._surf_boosters: list[list[Any]] = []
        self._liq_boosters: list[list[Any]] = []
        self.total_tree_leaves: int = 0
        self._is_fitted: bool = False

    def _extract_tabular_features(
        self,
        context_surface: Tensor,
        context_micro: Tensor,
        *,
        surface_mask: Tensor | None = None,
        har_features: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Extract strictly causal, zero-mask-leakage (B, 56) tabular features + (w_cur, log_w)."""
        base = self.sticky(context_surface, context_micro, surface_mask=surface_mask)
        w_cur = base["w_ctx_hat"]  # (B, N_k, N_tau)
        b, t_ctx, _, n_k, n_tau = context_surface.shape
        device = w_cur.device

        log_w_cur = torch.log(w_cur.clamp_min(1e-7))  # (B, N_k, N_tau)
        log_cur_flat = log_w_cur.flatten(1)
        f_cur = (log_cur_flat - self.pca_mean) @ self.pca_components.T  # (B, K)

        # Strictly masked early-half context PCA factors for surface momentum (0 mask leakage)
        half_t = max(1, t_ctx // 2)
        early_mask = surface_mask[:, :half_t] if surface_mask is not None else None
        w_early = self.sticky(
            context_surface[:, :half_t],
            context_micro[:, :half_t],
            surface_mask=early_mask,
        )["w_ctx_hat"]
        log_early_flat = torch.log(w_early.clamp_min(1e-7)).flatten(1)
        f_early = (log_early_flat - self.pca_mean) @ self.pca_components.T
        f_delta = f_cur - f_early  # (B, K)

        # Domain surface geometry from carry-forward w_cur
        k_grid = self.grid.k_tensor(device=device, dtype=torch.float32)
        atm_idx = int(torch.argmin(k_grid.abs()).item())
        put_idx = max(0, atm_idx - max(1, n_k // 4))
        call_idx = min(n_k - 1, atm_idx + max(1, n_k // 4))
        mid_tau = n_tau // 2
        atm_short = log_w_cur[:, atm_idx, 0]
        atm_mid = log_w_cur[:, atm_idx, mid_tau]
        atm_long = log_w_cur[:, atm_idx, -1]
        term_slope = atm_long - atm_short
        wing_skew = log_w_cur[:, put_idx, mid_tau] - log_w_cur[:, call_idx, mid_tau]

        # Strictly masked signed log GEX (channel 2) + last-bar observation coverage
        obs_bool = (
            (surface_mask > 0.5) if surface_mask is not None else (context_surface[:, :, 0] > 1e-6)
        )
        obs_f = obs_bool.float()
        gex_raw = context_surface[:, :, 2].float()
        gex_masked = torch.where(obs_bool, gex_raw, torch.zeros_like(gex_raw))
        obs_last_cnt = obs_f[:, -1].sum(dim=(-2, -1)).clamp_min(1.0)
        obs_ctx_cnt = obs_f.sum(dim=(1, 2, 3)).clamp_min(1.0)
        gex_last_mean = gex_masked[:, -1].sum(dim=(-2, -1)) / obs_last_cnt
        gex_ctx_mean = gex_masked.sum(dim=(1, 2, 3)) / obs_ctx_cnt
        gex_diff_sq = ((gex_masked - gex_ctx_mean.view(b, 1, 1, 1)) ** 2) * obs_f
        gex_ctx_std = torch.sqrt(gex_diff_sq.sum(dim=(1, 2, 3)) / obs_ctx_cnt + 1e-8)
        obs_last_frac = obs_f[:, -1].mean(dim=(-2, -1))

        surf_geom = torch.stack(
            (
                atm_short,
                atm_mid,
                atm_long,
                term_slope,
                wing_skew,
                obs_last_frac,
                gex_last_mean,
                gex_ctx_mean,
                gex_ctx_std,
            ),
            dim=-1,
        )  # (B, 9)

        # Microstructure context summaries (all 8 channels: last mean, last std, momentum)
        m = context_micro.float()  # (B, T_ctx, L_sub, C_m)
        bar_mean = m.mean(dim=2)  # (B, T_ctx, C_m)
        last_mean = bar_mean[:, -1]
        last_std = m[:, -1].std(dim=1, unbiased=False)
        ctx_mean = bar_mean.mean(dim=1)
        micro_delta = last_mean - ctx_mean

        # Strictly causal Corsi HAR features (drop leading constant intercept col 0)
        har = (
            har_features.float()
            if har_features is not None
            else HARRVLinearSurfaceBaseline._fallback_context_features(context_micro)
        )
        har_nc = har[:, 1:]  # (B, 11)

        feats = torch.cat(
            (har_nc, f_cur, f_delta, surf_geom, last_mean, last_std, micro_delta), dim=-1
        )
        feats = torch.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
        return feats, w_cur, log_w_cur

    def _fit_one_booster(
        self,
        x_fit: np.ndarray,
        y_fit: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
        *,
        seed: int,
    ) -> Any:
        n_fit = int(x_fit.shape[0])
        min_child = max(2, min(40, n_fit // 10))
        params: dict[str, Any] = {
            "objective": "regression",
            "metric": "l2",
            "boosting_type": "gbdt",
            "learning_rate": self.learning_rate,
            "num_leaves": min(self.num_leaves, max(4, n_fit // 4)),
            "min_child_samples": min_child,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "n_jobs": self.n_jobs,
            "verbosity": -1,
            "deterministic": True,
            "force_col_wise": True,
            "seed": int(seed),
            "feature_fraction_seed": int(seed) + 1,
            "bagging_seed": int(seed) + 2,
        }
        dtrain = lgb.Dataset(x_fit, label=y_fit, free_raw_data=False)
        callbacks: list[Any] = [lgb.log_evaluation(period=0)]
        valid_sets: list[Any] = []
        if x_val.shape[0] >= 8 and float(np.std(y_val)) > 1e-10:
            dval = lgb.Dataset(x_val, label=y_val, reference=dtrain, free_raw_data=False)
            valid_sets = [dval]
            callbacks.append(
                lgb.early_stopping(stopping_rounds=self.early_stopping_rounds, verbose=False)
            )
        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=self.num_boost_round,
            valid_sets=valid_sets or None,
            callbacks=callbacks,
        )
        return booster

    @staticmethod
    def _count_booster_leaves(booster: Any) -> int:
        best_it = int(getattr(booster, "best_iteration", 0) or 0)
        n_trees = best_it if best_it > 0 else int(booster.num_trees())
        try:
            dump = booster.dump_model(num_iteration=n_trees)
            return int(sum(int(t.get("num_leaves", 0)) for t in dump.get("tree_info", [])))
        except Exception:
            return n_trees

    @torch.no_grad()
    def fit_from_batcher(
        self,
        train_batcher: GPUResidentVolLiquidityBatcher,
        *,
        num_samples: int = 16384,
        seed: int = 13,
        chunk_size: int = 2048,
    ) -> LightGBMTabularBaseline:
        """Fit SVD PCA basis + multi-horizon LightGBM surface & liquidity ensembles on Train."""
        gen = torch.Generator(device="cpu").manual_seed(seed + 11)
        n_orig = int(train_batcher.valid_origins)
        n_take = min(int(num_samples), max(n_orig, 1))
        if n_take >= n_orig:
            origins_cpu = train_batcher.valid_origin_indices_cpu.clone()
        else:
            perm = torch.randperm(n_orig, generator=gen)[:n_take]
            origins_cpu = train_batcher.valid_origin_indices_cpu[perm]

        # Sort sampled Train origins strictly chronologically (by UTC ms timestamp when present)
        ts_all = train_batcher.bar_timestamps_ms
        has_ts = ts_all is not None and bool((ts_all > 0).all().item())
        if has_ts and ts_all is not None:
            order = torch.argsort(ts_all[origins_cpu], stable=True)
            origins_cpu = origins_cpu[order]
            sort_keys = ts_all[origins_cpu].numpy().astype(np.int64)
            end_keys = ts_all[origins_cpu + train_batcher.window_len - 1].numpy()
        else:
            origins_cpu, _ = torch.sort(origins_cpu)
            sort_keys = origins_cpu.numpy().astype(np.int64)
            end_keys = sort_keys + train_batcher.window_len - 1

        # Purged chronological 85/15 split inside Train for leak-free LightGBM early stopping
        val_start = max(16, int(round(0.85 * n_take)))
        if val_start >= n_take - 8:
            val_start = max(8, int(round(0.80 * n_take)))
        # Purge the entire context plus all targets, using actual timestamps
        # across overnight/weekend gaps. Small samples disable early stopping.
        boundary = sort_keys[min(val_start, n_take - 1)]
        fit_idx = np.flatnonzero(end_keys < boundary)
        val_idx = np.flatnonzero(sort_keys >= boundary)
        if fit_idx.size < 16 or val_idx.size < 8:
            fit_idx = np.arange(n_take, dtype=np.int64)
            val_idx = np.empty(0, dtype=np.int64)

        dev = train_batcher.device
        mask_gen = torch.Generator(device=dev).manual_seed(seed + 37)

        # Pass 1: collect carry-forward log-w on fit slice ONLY to fit SVD PCA without val leak
        log_cur_chunks: list[Tensor] = []
        w_cur_all: list[Tensor] = []
        fut_w_all: list[Tensor] = []
        fut_liq_all: list[Tensor] = []
        saved_masks: list[Tensor] = []

        for s in range(0, n_take, chunk_size):
            e = min(s + chunk_size, n_take)
            o_chunk_cpu = origins_cpu[s:e]
            o_chunk = o_chunk_cpu.to(device=dev)
            ctx_idx = o_chunk.unsqueeze(1) + train_batcher.ctx_offsets.unsqueeze(0)
            fut_idx = o_chunk.unsqueeze(1) + train_batcher.fut_offsets.unsqueeze(0)
            cur_idx = o_chunk + (train_batcher.context_steps - 1)

            ctx_surf = train_batcher.surfaces[ctx_idx]
            ctx_obs = train_batcher.observed_mask[ctx_idx]
            ctx_micro = train_batcher.micro[ctx_idx]
            fut_surf = train_batcher.surfaces[fut_idx]

            rand_keep = (
                torch.rand(ctx_obs.shape, device=dev, generator=mask_gen)
                < (1.0 - train_batcher.mask_ratio)
            ).to(train_batcher.dtype)
            s_mask = ctx_obs * rand_keep
            saved_masks.append(s_mask.cpu())

            w_c = self.sticky(ctx_surf, ctx_micro, surface_mask=s_mask)["w_ctx_hat"].cpu()
            w_cur_all.append(w_c)
            log_cur_chunks.append(torch.log(w_c.clamp_min(1e-7)).flatten(1))
            fut_w_all.append(fut_surf[:, :, 0].cpu().float())

            log_rv_t = torch.log(
                train_batcher.spot_vol[fut_idx] / train_batcher.spot_vol[cur_idx].unsqueeze(1)
            )
            log_spd_t = torch.log(
                train_batcher.spreads[fut_idx] / train_batcher.spreads[cur_idx].unsqueeze(1)
            )
            fut_liq_all.append(torch.stack((log_rv_t, log_spd_t), dim=-1).cpu().float())

        log_cur_cat = torch.cat(log_cur_chunks, dim=0).double()  # (N, M)
        w_cur_cat = torch.cat(w_cur_all, dim=0)  # (N, N_k, N_tau)
        fut_w_cat = torch.cat(fut_w_all, dim=0)  # (N, H, N_k, N_tau)
        fut_liq_cat = torch.cat(fut_liq_all, dim=0).numpy().astype(np.float32)  # (N, H, 2)

        fit_t = torch.from_numpy(fit_idx)
        fit_log_cur = log_cur_cat[fit_t]
        mean_vec = fit_log_cur.mean(dim=0)
        centered_fit = fit_log_cur - mean_vec
        _, _, vh = torch.linalg.svd(centered_fit, full_matrices=False)
        k_eff = min(self.n_factors, int(vh.shape[0]))
        comps = torch.zeros((self.n_factors, log_cur_cat.shape[1]), dtype=torch.float64)
        comps[:k_eff] = vh[:k_eff]

        self.pca_mean.copy_(mean_vec.float().to(self.pca_mean.device))
        self.pca_components.copy_(comps.float().to(self.pca_components.device))

        # Compute residual surface factor targets: Delta f_{t+h} = f_{t+h} - f_t
        f_cur_all = (log_cur_cat - mean_vec) @ comps.T  # (N, K)
        y_surf_delta = np.zeros((n_take, self.n_horizons, self.n_factors), dtype=np.float32)
        for hi in range(self.n_horizons):
            wf = fut_w_cat[:, hi]
            wf_filled = torch.where(wf > 1e-6, wf, w_cur_cat)
            log_fut_flat = torch.log(wf_filled.clamp_min(1e-7)).flatten(1).double()
            f_fut = (log_fut_flat - mean_vec) @ comps.T
            y_surf_delta[:, hi, :] = (f_fut - f_cur_all).float().numpy()

        # Pass 2: extract 56-dim strictly causal tabular features using the fitted PCA basis
        feat_chunks: list[np.ndarray] = []
        for idx_c, s in enumerate(range(0, n_take, chunk_size)):
            e = min(s + chunk_size, n_take)
            o_chunk_cpu = origins_cpu[s:e]
            o_chunk = o_chunk_cpu.to(device=dev)
            ctx_idx = o_chunk.unsqueeze(1) + train_batcher.ctx_offsets.unsqueeze(0)
            ctx_surf = train_batcher.surfaces[ctx_idx]
            ctx_micro = train_batcher.micro[ctx_idx]
            s_mask = saved_masks[idx_c].to(device=dev)
            har_c = compute_causal_har_features(train_batcher, o_chunk_cpu)
            x_c, _, _ = self._extract_tabular_features(
                ctx_surf, ctx_micro, surface_mask=s_mask, har_features=har_c
            )
            feat_chunks.append(x_c.cpu().numpy().astype(np.float32))

        x_all = np.concatenate(feat_chunks, axis=0)
        x_fit = x_all[fit_idx]
        x_val = x_all[val_idx]

        # Fit 4*K surface innovation boosters + 4*2 liquidity shock boosters
        surf_boosters: list[list[Any]] = []
        liq_boosters: list[list[Any]] = []
        total_leaves = 0

        for hi in range(self.n_horizons):
            row_s: list[Any] = []
            for ki in range(self.n_factors):
                b_s = self._fit_one_booster(
                    x_fit,
                    y_surf_delta[fit_idx, hi, ki],
                    x_val,
                    y_surf_delta[val_idx, hi, ki],
                    seed=seed + 100 * hi + ki,
                )
                row_s.append(b_s)
                total_leaves += self._count_booster_leaves(b_s)
            surf_boosters.append(row_s)

            row_l: list[Any] = []
            for ci in range(2):
                b_l = self._fit_one_booster(
                    x_fit,
                    fut_liq_cat[fit_idx, hi, ci],
                    x_val,
                    fut_liq_cat[val_idx, hi, ci],
                    seed=seed + 1000 + 100 * hi + ci,
                )
                row_l.append(b_l)
                total_leaves += self._count_booster_leaves(b_l)
            liq_boosters.append(row_l)

        self._surf_boosters = surf_boosters
        self._liq_boosters = liq_boosters
        self.total_tree_leaves = int(total_leaves)
        self._is_fitted = True
        return self

    @torch.no_grad()
    def forward(
        self,
        context_surface: Tensor,
        context_micro: Tensor,
        *,
        surface_mask: Tensor | None = None,
        har_features: Tensor | None = None,
    ) -> dict[str, Tensor]:
        feats, w_cur, log_w_cur = self._extract_tabular_features(
            context_surface,
            context_micro,
            surface_mask=surface_mask,
            har_features=har_features,
        )
        b, n_k, n_tau = w_cur.shape
        device = w_cur.device
        if not self._is_fitted:
            return {
                "w_ctx_hat": w_cur,
                "w_fut_hat": w_cur.unsqueeze(1).expand(b, self.n_horizons, n_k, n_tau).contiguous(),
                "liquidity_pred": torch.zeros(
                    (b, self.n_horizons, 2), device=device, dtype=torch.float32
                ),
            }

        x_np = feats.cpu().numpy().astype(np.float32)
        df_np = np.zeros((b, self.n_horizons, self.n_factors), dtype=np.float32)
        liq_np = np.zeros((b, self.n_horizons, 2), dtype=np.float32)

        for hi in range(self.n_horizons):
            for ki in range(self.n_factors):
                df_np[:, hi, ki] = self._surf_boosters[hi][ki].predict(x_np)
            for ci in range(2):
                liq_np[:, hi, ci] = self._liq_boosters[hi][ci].predict(x_np)

        df_t = torch.from_numpy(df_np).to(device=device, dtype=torch.float32)
        delta_log_w = torch.einsum("bhk,km->bhm", df_t, self.pca_components).view(
            b, self.n_horizons, n_k, n_tau
        )
        log_fut = (log_w_cur.unsqueeze(1) + delta_log_w).clamp(-16.0, 4.0)
        w_fut_hat = torch.exp(log_fut).clamp_min(1e-7)
        liq_pred = torch.from_numpy(liq_np).to(device=device, dtype=torch.float32)
        return {
            "w_ctx_hat": w_cur,
            "w_fut_hat": w_fut_hat,
            "liquidity_pred": liq_pred,
        }


class UnconstrainedMLPSurfaceHead(nn.Module):
    """Unconstrained positive MLP variance surface decoder (Ablation A3 — NO SSVI projection)."""

    def __init__(
        self,
        in_dim: int,
        grid: SurfaceGrid | None = None,
        *,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.grid = grid or SurfaceGrid()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, self.grid.n_k * self.grid.n_tau),
        )

    def forward(self, z: Tensor) -> Tensor:
        with torch.autocast(device_type=z.device.type, enabled=False):
            raw = self.net(z.float())
            w = F.softplus(raw - 2.0) + 1e-6
            return w.view(*z.shape[:-1], self.grid.n_k, self.grid.n_tau)


class SupervisedSameBackboneBaseline(nn.Module):
    """Exact controlled Ablation A4: identical WNO+SSM+Laplace+SSVI/eSSVI backbone, supervised.

    Removes EMA target encoder, PolarReg, and OU-GMM/AW2 latent transition loss while keeping
    100% of the architecture, HAR context, surface anchoring, and trainable parameter count
    identical to ``NAVLAWJEPA``.
    """

    horizons: Tensor

    def __init__(self, config: ModelConfig | None = None, grid: SurfaceGrid | None = None) -> None:
        super().__init__()
        self.config = config or MODEL_PRESETS["base_8m"]
        self.grid = grid or SurfaceGrid(n_k=self.config.n_k, n_tau=self.config.n_tau)
        self.register_buffer("horizons", torch.tensor(self.config.horizons, dtype=torch.float32))
        self.encoder = MultimodalEncoder(self.config)
        self.predictor = LaplaceLiftMoEPredictor(
            d_lat=self.config.d_lat,
            d_hidden=self.config.predictor_hidden,
            n_poles=self.config.n_poles,
            n_experts=self.config.n_experts,
            top_k=self.config.top_k,
        )
        self.surface_head: HardSSVISurfaceHead | HardESSVISurfaceHead
        if self.config.surface_head_type == "essvi":
            self.surface_head = HardESSVISurfaceHead(
                in_dim=self.config.d_lat,
                grid=self.grid,
                hidden_dim=max(192, self.config.d_model),
            )
        else:
            self.surface_head = HardSSVISurfaceHead(
                in_dim=self.config.d_lat,
                grid=self.grid,
                hidden_dim=max(128, self.config.d_model // 2),
            )
        self.liquidity_head = nn.Sequential(
            nn.Linear(self.config.d_lat, max(64, self.config.d_lat)),
            nn.GELU(),
            nn.Linear(max(64, self.config.d_lat), 2),
        )
        self.har_norm: nn.LayerNorm | None = None
        self.har_ctx_proj: nn.Sequential | None = None
        self.har_liq_skip: nn.Linear | None = None
        if self.config.use_har_context:
            self.har_norm = nn.LayerNorm(12)
            har_last = nn.Linear(max(64, self.config.d_lat), self.config.d_lat)
            nn.init.zeros_(har_last.weight)
            nn.init.zeros_(har_last.bias)
            self.har_ctx_proj = nn.Sequential(
                nn.Linear(12, max(64, self.config.d_lat)),
                nn.GELU(),
                har_last,
            )
            self.har_liq_skip = nn.Linear(12, len(self.config.horizons) * 2)
            nn.init.zeros_(self.har_liq_skip.weight)
            nn.init.zeros_(self.har_liq_skip.bias)

    def forward(
        self,
        context_surface: Tensor,
        context_micro: Tensor,
        future_surface: Tensor | None = None,
        future_micro: Tensor | None = None,
        *,
        surface_mask: Tensor | None = None,
        future_liquidity_targets: Tensor | None = None,
        context_har: Tensor | None = None,
    ) -> dict[str, Tensor]:
        del future_micro
        z_ctx = self.encoder(context_surface, context_micro, surface_mask=surface_mask)
        har_in: Tensor | None = None
        z_pred_in = z_ctx
        if self.config.use_har_context:
            if context_har is None or self.config.modality_mode == "surface_only":
                har_in = torch.zeros((z_ctx.shape[0], 12), device=z_ctx.device, dtype=torch.float32)
            else:
                har_in = context_har.to(device=z_ctx.device, dtype=torch.float32)
            if self.har_norm is not None and self.har_ctx_proj is not None:
                z_pred_in = z_ctx + self.har_ctx_proj(self.har_norm(har_in).to(z_ctx.dtype))

        pred = self.predictor(z_pred_in, self.horizons)
        if (
            self.config.use_surface_anchor
            and isinstance(self.surface_head, HardESSVISurfaceHead)
            and self.config.modality_mode != "micro_only"
        ):
            anchor = extract_causal_anchor_theta(context_surface, surface_mask, self.grid)
            w_ctx_hat, _ = self.surface_head(z_ctx, anchor_theta=anchor)
            w_fut_hat, _ = self.surface_head(pred["pred_mean"], anchor_theta=anchor)
        else:
            w_ctx_hat, _ = self.surface_head(z_ctx)
            w_fut_hat, _ = self.surface_head(pred["pred_mean"])

        liq_pred = self.liquidity_head(pred["pred_mean"])
        if har_in is not None and self.har_liq_skip is not None:
            with torch.autocast(device_type=z_ctx.device.type, enabled=False):
                har_skip = self.har_liq_skip(har_in).view(
                    z_ctx.shape[0], len(self.config.horizons), 2
                )
                liq_pred = liq_pred.float() + har_skip

        out: dict[str, Tensor] = {
            "z_ctx": z_ctx,
            "pred_mean": pred["pred_mean"],
            "w_ctx_hat": w_ctx_hat,
            "w_fut_hat": w_fut_hat,
            "liquidity_pred": liq_pred,
        }
        if future_surface is not None:
            with torch.autocast(device_type=z_ctx.device.type, enabled=False):
                w_ctx_raw = context_surface[:, -1, 0].float()
                w_fut_raw = future_surface[:, :, 0].float()
                ctx_obs = (w_ctx_raw > 1e-6).float()
                fut_obs = (w_fut_raw > 1e-6).float()
                ctx_err = F.smooth_l1_loss(
                    torch.log(w_ctx_hat.float()),
                    torch.log(w_ctx_raw.clamp_min(1e-7)),
                    reduction="none",
                )
                fut_err = F.smooth_l1_loss(
                    torch.log(w_fut_hat.float()),
                    torch.log(w_fut_raw.clamp_min(1e-7)),
                    reduction="none",
                )
                surf_loss = 0.5 * (
                    (ctx_err * ctx_obs).sum() / ctx_obs.sum().clamp_min(1.0)
                    + (fut_err * fut_obs).sum() / fut_obs.sum().clamp_min(1.0)
                )
                liq_loss = (
                    F.smooth_l1_loss(liq_pred.float(), future_liquidity_targets.float())
                    if future_liquidity_targets is not None
                    else z_ctx.new_zeros(())
                )
                total = surf_loss + liq_loss + self.config.balance_weight * pred["balance_loss"]
            out["loss"] = total
            out["surface_loss"] = surf_loss.detach()
            out["liquidity_loss"] = liq_loss.detach()
        return out


@dataclass(frozen=True, slots=True)
class TransformerBaselineConfig:
    """Configuration for parameter-matched Supervised Multimodal Transformer baseline."""

    name: str = "base_8m"
    d_model: int = 352
    n_heads: int = 8
    n_layers: int = 6
    d_ff: int = 1408
    dropout: float = 0.05
    context_steps: int = 8
    n_horizons: int = 4
    n_k: int = 16
    n_tau: int = 12
    surface_channels: int = 4
    sub_steps: int = 32
    micro_channels: int = 8
    use_hard_ssvi: bool = False  # False = pure standard Transformer; True = Hard SSVI/eSSVI
    surface_head_type: str = "ssvi"  # ssvi | essvi (used when use_hard_ssvi=True)
    use_har_context: bool = False
    use_surface_anchor: bool = False


TRANSFORMER_PRESETS: dict[str, TransformerBaselineConfig] = {
    "tiny": TransformerBaselineConfig(
        name="tiny", d_model=96, n_heads=4, n_layers=3, d_ff=384, context_steps=8
    ),
    "base_8m": TransformerBaselineConfig(
        name="base_8m", d_model=352, n_heads=8, n_layers=6, d_ff=1408, context_steps=8
    ),
}


class SupervisedTransformerBaseline(nn.Module):
    """Parameter-matched (~9.68M) Pre-LN dense self-attention Transformer (no JEPA / WNO / SSM)."""

    def __init__(
        self,
        config: TransformerBaselineConfig | None = None,
        grid: SurfaceGrid | None = None,
    ) -> None:
        super().__init__()
        self.config = config or TRANSFORMER_PRESETS["base_8m"]
        self.grid = grid or SurfaceGrid(n_k=self.config.n_k, n_tau=self.config.n_tau)

        surf_flat = (self.config.surface_channels + 1) * self.config.n_k * self.config.n_tau
        micro_flat = self.config.sub_steps * self.config.micro_channels
        self.surf_proj = nn.Linear(surf_flat, self.config.d_model)
        self.micro_proj = nn.Linear(micro_flat, self.config.d_model)
        self.max_tokens = 2 * self.config.context_steps + 1
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.config.d_model))
        self.pos_emb = nn.Parameter(
            torch.randn(1, self.max_tokens, self.config.d_model)
            * (1.0 / math.sqrt(self.config.d_model))
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.config.d_model,
            nhead=self.config.n_heads,
            dim_feedforward=self.config.d_ff,
            dropout=self.config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=self.config.n_layers,
            enable_nested_tensor=False,
        )
        self.final_norm = nn.LayerNorm(self.config.d_model)
        self.horizon_queries = nn.Parameter(
            torch.randn(1, self.config.n_horizons, self.config.d_model) * 0.02
        )
        self.horizon_mlp = nn.Sequential(
            nn.Linear(self.config.d_model, self.config.d_model),
            nn.GELU(),
            nn.LayerNorm(self.config.d_model),
        )
        self.surface_head: nn.Module
        if self.config.use_hard_ssvi:
            if self.config.surface_head_type == "essvi":
                self.surface_head = HardESSVISurfaceHead(
                    in_dim=self.config.d_model,
                    grid=self.grid,
                    hidden_dim=max(192, self.config.d_model // 2),
                )
            else:
                self.surface_head = HardSSVISurfaceHead(
                    in_dim=self.config.d_model,
                    grid=self.grid,
                    hidden_dim=max(128, self.config.d_model // 2),
                )
        else:
            self.surface_head = UnconstrainedMLPSurfaceHead(
                in_dim=self.config.d_model,
                grid=self.grid,
                hidden_dim=max(192, self.config.d_model // 2),
            )
        self.liquidity_head = nn.Sequential(
            nn.Linear(self.config.d_model, max(64, self.config.d_model // 2)),
            nn.GELU(),
            nn.Linear(max(64, self.config.d_model // 2), 2),
        )
        self.har_norm: nn.LayerNorm | None = None
        self.har_tok_proj: nn.Linear | None = None
        self.har_liq_skip: nn.Linear | None = None
        if self.config.use_har_context:
            self.har_norm = nn.LayerNorm(12)
            self.har_tok_proj = nn.Linear(12, self.config.d_model)
            nn.init.zeros_(self.har_tok_proj.weight)
            nn.init.zeros_(self.har_tok_proj.bias)
            self.har_liq_skip = nn.Linear(12, self.config.n_horizons * 2)
            nn.init.zeros_(self.har_liq_skip.weight)
            nn.init.zeros_(self.har_liq_skip.bias)

    def _decode_surface(self, h: Tensor, *, anchor_theta: Tensor | None = None) -> Tensor:
        if isinstance(self.surface_head, HardESSVISurfaceHead):
            w_essvi, _ = self.surface_head(h, anchor_theta=anchor_theta)
            w_e: Tensor = w_essvi
            return w_e
        if isinstance(self.surface_head, HardSSVISurfaceHead):
            w_ssvi, _ = self.surface_head(h)
            w_out: Tensor = w_ssvi
            return w_out
        w_raw: Tensor = self.surface_head(h)
        return w_raw

    def forward(
        self,
        context_surface: Tensor,
        context_micro: Tensor,
        future_surface: Tensor | None = None,
        future_micro: Tensor | None = None,
        *,
        surface_mask: Tensor | None = None,
        future_liquidity_targets: Tensor | None = None,
        context_har: Tensor | None = None,
    ) -> dict[str, Tensor]:
        del future_micro
        b, t_ctx = context_surface.shape[:2]
        if surface_mask is None:
            vis = torch.ones(
                (b, t_ctx, 1, self.grid.n_k, self.grid.n_tau),
                device=context_surface.device,
                dtype=context_surface.dtype,
            )
            masked_s = context_surface
        else:
            vis = surface_mask.unsqueeze(2).to(context_surface.dtype)
            masked_s = context_surface * vis

        s_in = torch.cat((masked_s, vis), dim=2).flatten(2)
        m_in = context_micro.flatten(2)
        s_tok = self.surf_proj(s_in)
        m_tok = self.micro_proj(m_in)
        cls_tok = self.cls_token.expand(b, -1, -1)
        tokens = torch.cat((cls_tok, s_tok, m_tok), dim=1)
        tokens = tokens + self.pos_emb[:, : tokens.shape[1], :]

        har_in: Tensor | None = None
        if self.config.use_har_context:
            har_in = (
                context_har.to(device=context_surface.device, dtype=torch.float32)
                if context_har is not None
                else torch.zeros((b, 12), device=context_surface.device, dtype=torch.float32)
            )
            if self.har_norm is not None and self.har_tok_proj is not None:
                har_bias = self.har_tok_proj(self.har_norm(har_in).to(tokens.dtype)).unsqueeze(1)
                tokens = torch.cat((tokens[:, :1, :] + har_bias, tokens[:, 1:, :]), dim=1)

        h_seq = self.final_norm(self.encoder(tokens))
        z_cls = h_seq[:, 0, :]
        h_fut = self.horizon_mlp(z_cls.unsqueeze(1) + self.horizon_queries)

        anchor = (
            extract_causal_anchor_theta(context_surface, surface_mask, self.grid)
            if (
                self.config.use_surface_anchor
                and isinstance(self.surface_head, HardESSVISurfaceHead)
            )
            else None
        )
        w_ctx_hat = self._decode_surface(z_cls, anchor_theta=anchor)
        w_fut_hat = self._decode_surface(h_fut, anchor_theta=anchor)
        liq_pred = self.liquidity_head(h_fut)
        if har_in is not None and self.har_liq_skip is not None:
            with torch.autocast(device_type=z_cls.device.type, enabled=False):
                har_skip = self.har_liq_skip(har_in).view(b, self.config.n_horizons, 2)
                liq_pred = liq_pred.float() + har_skip

        out: dict[str, Tensor] = {
            "z_ctx": z_cls,
            "w_ctx_hat": w_ctx_hat,
            "w_fut_hat": w_fut_hat,
            "liquidity_pred": liq_pred,
        }
        if future_surface is not None:
            with torch.autocast(device_type=z_cls.device.type, enabled=False):
                w_ctx_raw = context_surface[:, -1, 0].float()
                w_fut_raw = future_surface[:, :, 0].float()
                ctx_obs = (w_ctx_raw > 1e-6).float()
                fut_obs = (w_fut_raw > 1e-6).float()
                ctx_err = F.smooth_l1_loss(
                    torch.log(w_ctx_hat.float()),
                    torch.log(w_ctx_raw.clamp_min(1e-7)),
                    reduction="none",
                )
                fut_err = F.smooth_l1_loss(
                    torch.log(w_fut_hat.float()),
                    torch.log(w_fut_raw.clamp_min(1e-7)),
                    reduction="none",
                )
                ctx_loss = (ctx_err * ctx_obs).sum() / ctx_obs.sum().clamp_min(1.0)
                fut_loss = (fut_err * fut_obs).sum() / fut_obs.sum().clamp_min(1.0)
                surf_loss = 0.5 * (ctx_loss + fut_loss)
                liq_loss = (
                    F.smooth_l1_loss(liq_pred.float(), future_liquidity_targets.float())
                    if future_liquidity_targets is not None
                    else z_cls.new_zeros(())
                )
                total = surf_loss + liq_loss
            out["loss"] = total
            out["surface_loss"] = surf_loss.detach()
            out["liquidity_loss"] = liq_loss.detach()
        return out


class UnconstrainedMLPJEPA(nn.Module):
    """Ablation A3: full NAVL-AW-JEPA backbone with unconstrained MLP surface decoder (no SSVI)."""

    def __init__(self, config: ModelConfig | None = None, grid: SurfaceGrid | None = None) -> None:
        super().__init__()
        base_cfg = config or MODEL_PRESETS["base_8m"]
        self.config = base_cfg
        self.surface_recon_weight = float(base_cfg.surface_recon_weight)
        core_cfg = dataclasses.replace(base_cfg, surface_recon_weight=0.0)
        self.core = NAVLAWJEPA(config=core_cfg, grid=grid)
        self.grid = self.core.grid
        self.mlp_surface_head = UnconstrainedMLPSurfaceHead(
            in_dim=self.config.d_lat,
            grid=self.grid,
            hidden_dim=max(192, self.config.d_model // 2),
        )
        for p in self.core.surface_head.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update_ema(self, *, step: int | None = None, warmup_steps: int = 250) -> None:
        self.core.update_ema(step=step, warmup_steps=warmup_steps)

    def forward(
        self,
        context_surface: Tensor,
        context_micro: Tensor,
        future_surface: Tensor,
        future_micro: Tensor,
        *,
        surface_mask: Tensor | None = None,
        future_liquidity_targets: Tensor | None = None,
        context_har: Tensor | None = None,
    ) -> dict[str, Tensor]:
        out: dict[str, Tensor] = self.core(
            context_surface,
            context_micro,
            future_surface,
            future_micro,
            surface_mask=surface_mask,
            future_liquidity_targets=future_liquidity_targets,
            context_har=context_har,
        )
        w_ctx_hat = self.mlp_surface_head(out["z_ctx"])
        w_fut_hat = self.mlp_surface_head(out["pred_mean"])
        with torch.autocast(device_type=out["z_ctx"].device.type, enabled=False):
            w_ctx_raw = context_surface[:, -1, 0].float()
            w_fut_raw = future_surface[:, :, 0].float()
            ctx_obs = (w_ctx_raw > 1e-6).float()
            fut_obs = (w_fut_raw > 1e-6).float()
            ctx_err = F.smooth_l1_loss(
                torch.log(w_ctx_hat.float()),
                torch.log(w_ctx_raw.clamp_min(1e-7)),
                reduction="none",
            )
            fut_err = F.smooth_l1_loss(
                torch.log(w_fut_hat.float()),
                torch.log(w_fut_raw.clamp_min(1e-7)),
                reduction="none",
            )
            mlp_surf_loss = 0.5 * (
                (ctx_err * ctx_obs).sum() / ctx_obs.sum().clamp_min(1.0)
                + (fut_err * fut_obs).sum() / fut_obs.sum().clamp_min(1.0)
            )
            total = out["loss"] + self.surface_recon_weight * mlp_surf_loss
        out["loss"] = total
        out["surface_loss"] = mlp_surf_loss.detach()
        out["w_ctx_hat"] = w_ctx_hat
        out["w_fut_hat"] = w_fut_hat
        return out
