"""Unified paper benchmark evaluator across all 4 tasks + per-horizon + C++20 bootstrap.

Evaluates every model (primary NAVL-AW-JEPA, ablations, neural baselines, and classical
econometric/practitioner baselines) on the EXACT same chronological purged test origins and
surface masks across:
- Task 1: Implied volatility surface forecasting (overall + per-horizon 5m/20m/75m/5h IV RMSE %,
  log-w MAE), masked completion IV RMSE %, and static no-arbitrage audit (Calendar & Butterfly %);
- Task 2: Cross-modal underlying liquidity stress forecasting (RV spike RMSE/R^2, spread
  widening RMSE/R^2, top-10% tail stress AUROC, plus per-horizon RV/spread RMSE) stratified by
  Negative-GEX vs Nonnegative-GEX regimes;
- Task 3: Simulator-free real-price TRUE Delta-Vega hedging of a short 7d 10%-OTM put using
  spot + a 30d ATM call over 12-hour episodes with both underlying and option spread costs;
- Task 4: Representation stress-norm Spearman rho + paired 10,000-rep C++20 moving-block
  bootstrap CIs (block_len in observations) and Holm-Bonferroni corrected p-values.
"""

from __future__ import annotations

import inspect
import math
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from fin_jepa.data.memmap_store import GPUResidentVolLiquidityBatcher
from fin_jepa.eval.hedging import evaluate_true_delta_vega_hedging
from fin_jepa.models.baselines import UnconstrainedMLPJEPA, compute_causal_har_features
from fin_jepa.models.navl_aw_jepa import NAVLAWJEPA, count_parameters
from fin_jepa.native.accel import moving_block_bootstrap_fast
from fin_jepa.surface.no_arbitrage import SurfaceGrid, static_arbitrage_diagnostics


def _format_horizon_label(bars: int, bar_minutes: int) -> str:
    mins = int(bars) * max(int(bar_minutes), 1)
    if mins % 60 == 0 and mins >= 60:
        return f"{mins // 60}h"
    return f"{mins}m"


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Compute exact 1-based average ranks with tie handling (pure NumPy)."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    n = arr.size
    if n == 0:
        return np.empty((0,), dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    sorted_v = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_v[j] == sorted_v[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_r
        i = j
    return ranks


def binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact Mann-Whitney / rank AUROC with tie handling (returns 0.5 on degenerate labels)."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = (np.asarray(labels).ravel() > 0.5).astype(np.int64)
    valid = np.isfinite(s)
    s = s[valid]
    y = y[valid]
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = _average_ranks(s)
    pos_rank_sum = float(ranks[y == 1].sum())
    auc = (pos_rank_sum - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg)
    return float(max(0.0, min(1.0, auc)))


def spearman_rank_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Exact Spearman rank correlation with average tie ranks."""
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    valid = np.isfinite(xa) & np.isfinite(ya)
    xa = xa[valid]
    ya = ya[valid]
    if xa.size < 4:
        return 0.0
    rx = _average_ranks(xa)
    ry = _average_ranks(ya)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(rx, ry) / denom)


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni FWER-adjusted p-values preserving key names."""
    if not p_values:
        return {}
    items = sorted(p_values.items(), key=lambda kv: float(kv[1]))
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for idx, (key, raw_p) in enumerate(items):
        val = min(1.0, max(0.0, float(raw_p) * float(m - idx)))
        running_max = max(running_max, val)
        adjusted[key] = running_max
    return {k: adjusted[k] for k in p_values}


def _r2_score(pred: np.ndarray, target: np.ndarray) -> float:
    p = np.asarray(pred, dtype=np.float64).ravel()
    t = np.asarray(target, dtype=np.float64).ravel()
    valid = np.isfinite(p) & np.isfinite(t)
    p = p[valid]
    t = t[valid]
    if t.size < 2:
        return 0.0
    ss_res = float(np.sum((t - p) ** 2))
    ss_tot = float(np.sum((t - t.mean()) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


@dataclass(frozen=True, slots=True)
class BenchmarkMetrics:
    """Complete 4-task + per-horizon out-of-sample benchmark summary for a single model."""

    name: str
    family: str
    trainable_params: int
    n_eval_windows: int
    # Task 1: Implied Volatility Surface Forecasting & Static No-Arbitrage
    iv_rmse_pct: float
    log_w_mae: float
    masked_ctx_iv_rmse_pct: float
    cal_arb_pct: float
    bfly_arb_pct: float
    # Task 2: Cross-Modal Liquidity Stress (Overall + Negative-GEX vs Nonnegative-GEX Split)
    rv_rmse: float
    rv_r2: float
    spread_rmse: float
    spread_r2: float
    tail_stress_auroc: float
    neg_gex_rv_rmse: float
    neg_gex_spread_rmse: float
    neg_gex_tail_auroc: float
    neg_gex_count: int
    pos_gex_rv_rmse: float
    pos_gex_spread_rmse: float
    pos_gex_tail_auroc: float
    pos_gex_count: int
    # Task 3: Simulator-Free Real-Price Simulated Delta-Vega OTM Hedging
    hedge_pnl_rmse: float
    hedge_cvar_95: float
    hedge_spread_cost: float
    hedge_paths: int
    # Disaggregated per-horizon metrics (e.g. 5m, 20m, 75m, 5h)
    iv_rmse_by_horizon_pct: dict[str, float]
    rv_rmse_by_horizon: dict[str, float]
    spread_rmse_by_horizon: dict[str, float]
    # Task 4: Latent Representation Stress Geometry & Frozen Linear Probe
    stress_norm_rho: float | None = None
    innovation_rank: float | None = None
    repr_rank: float | None = None
    mean_r: float | None = None
    eta_mu: float | None = None
    z_probe_rv_r2: float | None = None
    z_probe_spread_r2: float | None = None
    z_probe_tail_auroc: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class EvaluationBundle:
    """Aggregate metrics + chronologically aligned per-window error arrays for paired bootstrap."""

    metrics: BenchmarkMetrics
    window_iv_sq_err: np.ndarray
    window_iv_sq_by_horizon: dict[str, np.ndarray]
    window_liq_sq_err: np.ndarray
    path_hedge_sq_pnl: np.ndarray


@dataclass(frozen=True, slots=True)
class PairwiseBootstrapReport:
    """Paired moving-block bootstrap comparison (comparator_err - primary_err)."""

    metric: str
    primary_name: str
    comparator_name: str
    mean_diff: float
    ci_lo: float
    ci_hi: float
    p_raw: float
    p_holm: float
    backend: str
    observations: int = 0
    block_length: int = 0
    fold_sizes: tuple[int, ...] = ()
    replicates: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _forward_model(
    model: nn.Module,
    batch: dict[str, Tensor],
    *,
    use_bf16: bool,
    device: torch.device,
    har_features: Tensor | None = None,
) -> dict[str, Tensor]:
    """Pure causal inference dispatch (never touches future tensors; safe for any batch >= 1)."""
    ctx_s = batch["context_surface"]
    ctx_m = batch["context_micro"]
    s_mask = batch["surface_mask"]
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        if isinstance(model, NAVLAWJEPA):
            c = model.predict_causal(ctx_s, ctx_m, surface_mask=s_mask, context_har=har_features)
            return {
                "z_ctx": c["z_ctx"],
                "w_ctx_hat": c["w_ctx_hat"],
                "w_fut_hat": c["w_fut_hat"],
                "liquidity_pred": c["liquidity_pred"],
            }
        if isinstance(model, UnconstrainedMLPJEPA):
            c = model.core.predict_causal(
                ctx_s, ctx_m, surface_mask=s_mask, context_har=har_features
            )
            w_ctx_hat = model.mlp_surface_head(c["z_ctx"])
            w_fut_hat = model.mlp_surface_head(c["pred"]["pred_mean"])
            return {
                "z_ctx": c["z_ctx"],
                "w_ctx_hat": w_ctx_hat,
                "w_fut_hat": w_fut_hat,
                "liquidity_pred": c["liquidity_pred"],
            }
        params = inspect.signature(model.forward).parameters
        if "context_har" in params:
            out_ch: dict[str, Tensor] = model(
                ctx_s,
                ctx_m,
                surface_mask=s_mask,
                context_har=har_features,
            )
            return out_ch
        if "har_features" in params:
            out_har: dict[str, Tensor] = model(
                ctx_s,
                ctx_m,
                surface_mask=s_mask,
                har_features=har_features,
            )
            return out_har
        out_base: dict[str, Tensor] = model(ctx_s, ctx_m, surface_mask=s_mask)
        return out_base


def _chronological_eval_origins(
    batcher: GPUResidentVolLiquidityBatcher,
    max_windows: int,
) -> Tensor:
    """Select up to ``max_windows`` evenly strided origins in strict chronological order."""
    origins = batcher.valid_origin_indices_cpu
    if batcher.bar_timestamps_ms is not None and bool((batcher.bar_timestamps_ms > 0).all().item()):
        order = torch.argsort(batcher.bar_timestamps_ms[origins], stable=True)
        origins = origins[order]
    else:
        origins, _ = torch.sort(origins)

    n_total = int(origins.numel())
    if n_total <= max_windows:
        return origins
    idx = torch.linspace(0, n_total - 1, steps=max_windows).round().to(torch.long)
    return origins[idx]


def _gather_origins_batch(
    batcher: GPUResidentVolLiquidityBatcher,
    origins_cpu: Tensor,
    *,
    mask_gen: torch.Generator,
    apply_random_mask: bool = True,
) -> dict[str, Tensor]:
    origins = origins_cpu.to(device=batcher.device)
    ctx_idx = origins.unsqueeze(1) + batcher.ctx_offsets.unsqueeze(0)
    fut_idx = origins.unsqueeze(1) + batcher.fut_offsets.unsqueeze(0)
    cur_idx = origins + (batcher.context_steps - 1)

    ctx_surf = batcher.surfaces[ctx_idx]
    ctx_obs = batcher.observed_mask[ctx_idx]
    ctx_micro = batcher.micro[ctx_idx]
    fut_surf = batcher.surfaces[fut_idx]
    fut_micro = batcher.micro[fut_idx]

    if apply_random_mask:
        rand_keep = (
            torch.rand(ctx_obs.shape, device=batcher.device, generator=mask_gen)
            < (1.0 - batcher.mask_ratio)
        ).to(batcher.dtype)
        surface_mask = ctx_obs * rand_keep
    else:
        surface_mask = ctx_obs

    log_rv = torch.log(batcher.spot_vol[fut_idx] / batcher.spot_vol[cur_idx].unsqueeze(1))
    log_spd = torch.log(batcher.spreads[fut_idx] / batcher.spreads[cur_idx].unsqueeze(1))
    fut_liq = torch.stack((log_rv, log_spd), dim=-1)

    return {
        "context_surface": ctx_surf,
        "context_micro": ctx_micro,
        "surface_mask": surface_mask,
        "future_surface": fut_surf,
        "future_micro": fut_micro,
        "future_liquidity_targets": fut_liq,
    }


def _select_hedge_episode_origins(
    batcher: GPUResidentVolLiquidityBatcher,
    *,
    episode_len: int,
    step_stride: int,
    max_paths: int,
    min_paths: int = 16,
) -> tuple[list[int], int]:
    """Select non-overlapping contiguous test origins supporting ``episode_len`` strided steps.

    Automatically steps down ``step_stride`` (12 -> 6 -> 4 -> 2 -> 1) when a shorter split (e.g.,
    4-month US Equities RTH with 78 bars/day) yields fewer than ``min_paths`` non-overlapping
    episodes, preventing degenerate 1-element bootstrap folds while keeping long Crypto splits
    unchanged at full 12-bar (1h) rebalancing.
    """
    origins = batcher.valid_origin_indices_cpu.tolist()
    if not origins:
        return [], step_stride
    origins.sort()
    n_steps = batcher.n_steps
    vbm = batcher.valid_bar_mask_cpu
    seg = batcher.segment_ids_cpu

    stride_choices = [step_stride]
    for fallback in (6, 4, 2, 1):
        if fallback < step_stride:
            stride_choices.append(fallback)

    best_candidates: list[int] = []
    best_stride = step_stride
    target_min = min(int(min_paths), int(max_paths))

    for chosen_stride in stride_choices:
        span_bars = (episode_len - 1) * chosen_stride
        need_end = batcher.window_len + span_bars
        candidates: list[int] = []
        min_next = -1
        for o in origins:
            if o < min_next:
                continue
            end = o + need_end
            if end > n_steps:
                continue
            if vbm is not None and int(vbm[o:end].min().item()) == 0:
                continue
            if seg is not None and int(seg[o].item()) != int(seg[end - 1].item()):
                continue
            candidates.append(int(o))
            min_next = o + max(span_bars, 1)
        if len(candidates) > len(best_candidates):
            best_candidates = candidates
            best_stride = chosen_stride
        if len(candidates) >= target_min:
            if len(candidates) <= max_paths:
                return candidates, chosen_stride
            idxs = np.linspace(0, len(candidates) - 1, num=max_paths).round().astype(np.int64)
            return [candidates[int(i)] for i in idxs], chosen_stride

    if best_candidates:
        if len(best_candidates) <= max_paths:
            return best_candidates, best_stride
        idxs = np.linspace(0, len(best_candidates) - 1, num=max_paths).round().astype(np.int64)
        return [best_candidates[int(i)] for i in idxs], best_stride

    return [], step_stride


@torch.no_grad()
def _evaluate_real_price_hedging(
    model: nn.Module,
    batcher: GPUResidentVolLiquidityBatcher,
    *,
    grid: SurfaceGrid,
    device: torch.device,
    use_bf16: bool,
    episode_len: int = 13,
    step_stride: int = 12,
    max_paths: int = 128,
) -> tuple[float, float, float, int, np.ndarray]:
    """Simulate a short put hedge using grid IV proxies and reconstructed prices."""
    ep_origins, actual_stride = _select_hedge_episode_origins(
        batcher, episode_len=episode_len, step_stride=step_stride, max_paths=max_paths
    )
    if not ep_origins:
        return 0.0, 0.0, 0.0, 0, np.empty((0,), dtype=np.float64)

    n_paths = len(ep_origins)
    k_t = grid.k_tensor(device="cpu")
    tau_t = grid.tau_tensor(device="cpu")
    # Target option: 7-day 10%-OTM put (strong wing skew & gamma/vega sensitivity)
    otm_k_idx = int(torch.argmin((k_t - (-0.10)).abs()).item())
    k_otm_val = float(k_t[otm_k_idx].item())
    tgt_tau_idx = int(torch.argmin((tau_t - (7.0 / 365.0)).abs()).item())
    tgt_tau_0 = float(tau_t[tgt_tau_idx].item())
    # Hedge option: 30-day ATM call (liquid vega hedge instrument)
    atm_k_idx = int(torch.argmin(k_t.abs()).item())
    hdg_tau_idx = int(torch.argmin((tau_t - (30.0 / 365.0)).abs()).item())
    hdg_tau_0 = float(tau_t[hdg_tau_idx].item())

    # Pick forecast horizon index closest to actual_stride (e.g. h=15 for 1h stride=12)
    h_idx = min(
        range(len(batcher.horizons)),
        key=lambda i: abs(batcher.horizons[i] - actual_stride),
    )

    bars_per_year = max(float(batcher.bars_per_year), 1.0)
    dt_step_years = float(actual_stride) / bars_per_year

    # v3 real ETL normalizes cumulative log returns by bar RV. Do not select
    # a return convention using future test observations.
    is_variance_normalized = batcher.bar_timestamps_ms is not None

    spot_paths = torch.full((n_paths, episode_len), 100.0, dtype=torch.float32)
    tgt_real_iv = torch.zeros((n_paths, episode_len), dtype=torch.float32)
    tgt_pred_iv = torch.zeros((n_paths, episode_len), dtype=torch.float32)
    hdg_real_iv = torch.zeros((n_paths, episode_len), dtype=torch.float32)
    hdg_pred_iv = torch.zeros((n_paths, episode_len), dtype=torch.float32)
    tgt_tau_paths = torch.zeros((n_paths, episode_len), dtype=torch.float32)
    hdg_tau_paths = torch.zeros((n_paths, episode_len), dtype=torch.float32)
    u_half_spread = torch.zeros((n_paths, episode_len), dtype=torch.float32)
    opt_ba_iv_spread = torch.zeros((n_paths, episode_len), dtype=torch.float32)

    orig_t = torch.tensor(ep_origins, dtype=torch.long)
    last_tgt_iv = torch.full((n_paths,), 0.60, dtype=torch.float32)
    last_hdg_iv = torch.full((n_paths,), 0.55, dtype=torch.float32)

    for step in range(episode_len):
        step_origins = orig_t + step * actual_stride
        cur_bars = step_origins + (batcher.context_steps - 1)
        cur_bars_dev = cur_bars.to(device=batcher.device)

        # Accumulate exact multi-bar realized log return across all bars in (prev_bar, cur_bar]
        if step > 0:
            cum_ret = torch.zeros(n_paths, dtype=torch.float32)
            prev_bars = orig_t + (step - 1) * actual_stride + (batcher.context_steps - 1)
            for offset in range(1, actual_stride + 1):
                b_idx = (prev_bars + offset).to(device=batcher.device)
                raw_r = batcher.micro[b_idx, -1, 0].float().cpu()
                if is_variance_normalized:
                    rv_b = batcher.spot_vol[b_idx].float().cpu()
                    bar_r = raw_r * (rv_b / math.sqrt(bars_per_year))
                else:
                    bar_r = raw_r
                cum_ret = cum_ret + bar_r.clamp(-0.15, 0.15)
            spot_paths[:, step] = spot_paths[:, step - 1] * torch.exp(cum_ret.clamp(-0.35, 0.35))

        rv_fb = batcher.spot_vol[cur_bars_dev].float().cpu().clamp(0.05, 3.0)

        w_tgt_r = batcher.surfaces[cur_bars_dev, 0, otm_k_idx, tgt_tau_idx].float().cpu()
        obs_t = w_tgt_r > 1e-6
        iv_t = torch.sqrt((w_tgt_r / max(tgt_tau_0, 1e-5)).clamp_min(1e-6)).clamp(0.05, 3.0)
        last_tgt_iv = torch.where(obs_t, iv_t, rv_fb if step == 0 else last_tgt_iv)
        tgt_real_iv[:, step] = last_tgt_iv

        w_hdg_r = batcher.surfaces[cur_bars_dev, 0, atm_k_idx, hdg_tau_idx].float().cpu()
        obs_h = w_hdg_r > 1e-6
        iv_h = torch.sqrt((w_hdg_r / max(hdg_tau_0, 1e-5)).clamp_min(1e-6)).clamp(0.05, 3.0)
        last_hdg_iv = torch.where(obs_h, iv_h, rv_fb if step == 0 else last_hdg_iv)
        hdg_real_iv[:, step] = last_hdg_iv

        # Causal model surface forecast at horizon h_idx using strictly historical context
        dummy_gen = torch.Generator(device=batcher.device).manual_seed(13 + step)
        step_batch = _gather_origins_batch(
            batcher, step_origins, mask_gen=dummy_gen, apply_random_mask=False
        )
        har_f = compute_causal_har_features(batcher, step_origins)
        out = _forward_model(
            model, step_batch, use_bf16=use_bf16, device=device, har_features=har_f
        )
        w_fut = out["w_fut_hat"][:, h_idx].float().cpu()  # (B, N_k, N_tau)
        tgt_pred_iv[:, step] = torch.sqrt(
            (w_fut[:, otm_k_idx, tgt_tau_idx] / max(tgt_tau_0, 1e-5)).clamp_min(1e-6)
        ).clamp(0.05, 3.0)
        hdg_pred_iv[:, step] = torch.sqrt(
            (w_fut[:, atm_k_idx, hdg_tau_idx] / max(hdg_tau_0, 1e-5)).clamp_min(1e-6)
        ).clamp(0.05, 3.0)

        tgt_tau_paths[:, step] = max(tgt_tau_0 - step * dt_step_years, 1e-4)
        hdg_tau_paths[:, step] = max(hdg_tau_0 - step * dt_step_years, 1e-4)

        rel_spd = batcher.spreads[cur_bars_dev].float().cpu().clamp(1e-6, 0.05)
        u_half_spread[:, step] = 0.5 * rel_spd * spot_paths[:, step]
        ba_ch = batcher.surfaces[cur_bars_dev, 1, atm_k_idx, hdg_tau_idx].float().cpu()
        opt_ba_iv_spread[:, step] = torch.where(ba_ch > 1e-4, ba_ch, torch.full_like(ba_ch, 0.01))

    tgt_strikes = torch.full((n_paths,), 100.0 * math.exp(k_otm_val), dtype=torch.float32)
    hdg_strikes = torch.full((n_paths,), 100.0, dtype=torch.float32)
    report, net_pnl = evaluate_true_delta_vega_hedging(
        spot_path=spot_paths,
        target_real_iv=tgt_real_iv,
        target_pred_iv=tgt_pred_iv,
        target_strike=tgt_strikes,
        target_tau=tgt_tau_paths,
        hedge_real_iv=hdg_real_iv,
        hedge_pred_iv=hdg_pred_iv,
        hedge_strike=hdg_strikes,
        hedge_tau=hdg_tau_paths,
        underlying_half_spread=u_half_spread,
        hedge_option_ba_iv_spread=opt_ba_iv_spread,
        target_is_call=False,
        hedge_is_call=True,
    )
    sq_pnl = net_pnl.square().numpy().astype(np.float64)
    return (
        report.rmse_hedged_pnl,
        report.cvar_95,
        report.mean_spread_cost,
        n_paths,
        sq_pnl,
    )


@torch.no_grad()
def _fit_and_score_z_probe(
    model: nn.Module,
    train_batcher: GPUResidentVolLiquidityBatcher,
    z_eval: Tensor,
    rv_true: np.ndarray,
    spd_true: np.ndarray,
    tail_labels: np.ndarray,
    *,
    batch_size: int,
    max_probe_train_windows: int,
    eval_seed: int,
    use_bf16: bool,
    device: torch.device,
) -> tuple[float, float, float]:
    """Fit a strictly causal Ridge probe on frozen train ``z_t`` (NO HAR skip) and score on eval."""
    tr_origins = _chronological_eval_origins(train_batcher, max_windows=max_probe_train_windows)
    n_tr = int(tr_origins.numel())
    if n_tr < 16 or z_eval.shape[0] < 8:
        return 0.0, 0.0, 0.5
    mask_gen = torch.Generator(device=device).manual_seed(eval_seed + 131)
    z_tr_list: list[Tensor] = []
    y_tr_list: list[Tensor] = []
    for start in range(0, n_tr, batch_size):
        chunk = tr_origins[start : start + batch_size]
        batch = _gather_origins_batch(
            train_batcher, chunk, mask_gen=mask_gen, apply_random_mask=True
        )
        har_f = compute_causal_har_features(train_batcher, chunk)
        out = _forward_model(model, batch, use_bf16=use_bf16, device=device, har_features=har_f)
        if "z_ctx" not in out:
            return 0.0, 0.0, 0.5
        z_tr_list.append(out["z_ctx"].detach().float().cpu())
        y_tr_list.append(batch["future_liquidity_targets"].detach().float().cpu())
    x_tr = torch.cat(z_tr_list, dim=0).double()
    y_tr = torch.cat(y_tr_list, dim=0).double().reshape(x_tr.shape[0], -1)
    x_te = z_eval.double()
    x_mu = x_tr.mean(dim=0, keepdim=True)
    y_mu = y_tr.mean(dim=0, keepdim=True)
    x_tr_c = x_tr - x_mu
    y_tr_c = y_tr - y_mu
    x_te_c = x_te - x_mu
    d = x_tr_c.shape[1]
    alpha = 1e-2 * max(float(x_tr_c.square().mean().item()), 1e-6) * float(x_tr_c.shape[0])
    gram = x_tr_c.T @ x_tr_c + alpha * torch.eye(d, dtype=torch.float64)
    rhs = x_tr_c.T @ y_tr_c
    try:
        w = torch.linalg.solve(gram, rhs)
    except RuntimeError:
        w = torch.linalg.lstsq(gram, rhs).solution
    pred = (x_te_c @ w + y_mu).reshape(x_te.shape[0], -1, 2).numpy()
    rv_r2 = _r2_score(pred[:, :, 0], rv_true)
    spd_r2 = _r2_score(pred[:, :, 1], spd_true)
    auroc = binary_auroc(pred.mean(axis=(1, 2)), tail_labels)
    return rv_r2, spd_r2, auroc


@torch.no_grad()
def evaluate_model_on_batcher(
    model: nn.Module,
    test_batcher: GPUResidentVolLiquidityBatcher,
    *,
    name: str,
    family: str = "navl_aw_jepa",
    grid: SurfaceGrid | None = None,
    batch_size: int = 256,
    max_eval_windows: int = 2048,
    max_hedge_paths: int = 128,
    hedge_episode_len: int = 13,
    hedge_step_stride: int = 12,
    eval_seed: int = 202607,
    use_bf16: bool = False,
    train_batcher: GPUResidentVolLiquidityBatcher | None = None,
) -> EvaluationBundle:
    """Evaluate one model across all 4 paper tasks + per-horizon breakdown on locked Test split."""
    was_training = model.training
    model.eval()
    device = test_batcher.device
    surf_grid = grid or SurfaceGrid(
        n_k=int(test_batcher.surfaces.shape[2]),
        n_tau=int(test_batcher.surfaces.shape[3]),
    )
    k_t = surf_grid.k_tensor(device=device)
    tau_t = surf_grid.tau_tensor(device=device)
    tau_view = tau_t.view(1, 1, 1, surf_grid.n_tau)
    tau_ctx_view = tau_t.view(1, 1, surf_grid.n_tau)
    h_labels = [_format_horizon_label(h, test_batcher.bar_minutes) for h in test_batcher.horizons]
    n_h = len(h_labels)

    origins = _chronological_eval_origins(test_batcher, max_windows=max_eval_windows)
    n_win = int(origins.numel())

    fork_devices = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(eval_seed)
        mask_gen = torch.Generator(device=device).manual_seed(eval_seed + 31)

        win_iv_sq_list: list[np.ndarray] = []
        win_iv_sq_h_lists: dict[str, list[np.ndarray]] = {lbl: [] for lbl in h_labels}
        win_liq_sq_list: list[np.ndarray] = []

        total_iv_sq_sum = 0.0
        total_iv_cnt = 0.0
        h_iv_sq_sum = [0.0 for _ in range(n_h)]
        h_iv_cnt = [0.0 for _ in range(n_h)]
        total_log_w_abs_sum = 0.0
        masked_ctx_sq_sum = 0.0
        masked_ctx_cnt = 0.0
        cal_viols: list[float] = []
        bfly_viols: list[float] = []
        cal_weights: list[int] = []

        rv_pred_list: list[np.ndarray] = []
        rv_true_list: list[np.ndarray] = []
        spd_pred_list: list[np.ndarray] = []
        spd_true_list: list[np.ndarray] = []
        stress_pred_list: list[np.ndarray] = []
        stress_true_list: list[np.ndarray] = []
        gex_sign_list: list[np.ndarray] = []
        z_norm_list: list[np.ndarray] = []
        z_ctx_list: list[Tensor] = []
        innovations: list[Tensor] = []

        for start in range(0, n_win, batch_size):
            chunk_orig = origins[start : start + batch_size]
            batch = _gather_origins_batch(
                test_batcher, chunk_orig, mask_gen=mask_gen, apply_random_mask=True
            )
            har_f = compute_causal_har_features(test_batcher, chunk_orig)
            out = _forward_model(model, batch, use_bf16=use_bf16, device=device, har_features=har_f)

            # Task 1: Future surface forecasting (overall + per horizon) & static arbitrage
            w_fut_hat = out["w_fut_hat"].float().clamp_min(1e-7)
            w_fut_true = batch["future_surface"][:, :, 0].float()
            fut_obs = w_fut_true > 1e-6

            iv_hat_pct = torch.sqrt(w_fut_hat / tau_view) * 100.0
            iv_true_pct = torch.sqrt(w_fut_true.clamp_min(1e-7) / tau_view) * 100.0
            sq_iv = (iv_hat_pct - iv_true_pct).square()
            obs_f = fut_obs.float()

            total_iv_sq_sum += float((sq_iv * obs_f).sum().item())
            total_iv_cnt += float(obs_f.sum().item())
            for hi, lbl in enumerate(h_labels):
                h_sq = sq_iv[:, hi] * obs_f[:, hi]
                h_cnt = obs_f[:, hi]
                h_iv_sq_sum[hi] += float(h_sq.sum().item())
                h_iv_cnt[hi] += float(h_cnt.sum().item())
                per_w_h = (
                    (h_sq.sum(dim=(1, 2)) / h_cnt.sum(dim=(1, 2)).clamp_min(1.0)).cpu().numpy()
                )
                per_w_h[h_cnt.sum(dim=(1, 2)).cpu().numpy() == 0] = np.nan
                win_iv_sq_h_lists[lbl].append(per_w_h.astype(np.float64))

            abs_log_w = (torch.log(w_fut_hat) - torch.log(w_fut_true.clamp_min(1e-7))).abs() * obs_f
            total_log_w_abs_sum += float(abs_log_w.sum().item())

            per_win_cnt = obs_f.sum(dim=(1, 2, 3)).clamp_min(1.0)
            per_win_iv_sq = ((sq_iv * obs_f).sum(dim=(1, 2, 3)) / per_win_cnt).cpu().numpy()
            per_win_iv_sq[obs_f.sum(dim=(1, 2, 3)).cpu().numpy() == 0] = np.nan
            win_iv_sq_list.append(per_win_iv_sq.astype(np.float64))

            # Task 1b: Masked current surface completion (hidden observed cells only)
            w_ctx_hat = out["w_ctx_hat"].float().clamp_min(1e-7)
            w_ctx_true = batch["context_surface"][:, -1, 0].float()
            hidden_obs = (w_ctx_true > 1e-6) & (batch["surface_mask"][:, -1] < 0.5)
            if bool(hidden_obs.any().item()):
                iv_ctx_hat = torch.sqrt(w_ctx_hat / tau_ctx_view) * 100.0
                iv_ctx_true = torch.sqrt(w_ctx_true.clamp_min(1e-7) / tau_ctx_view) * 100.0
                h_f = hidden_obs.float()
                masked_ctx_sq_sum += float(((iv_ctx_hat - iv_ctx_true).square() * h_f).sum().item())
                masked_ctx_cnt += float(h_f.sum().item())

            arb = static_arbitrage_diagnostics(w_fut_hat, k_t, tau_t)
            cal_viols.append(arb.calendar_violation_rate)
            bfly_viols.append(arb.butterfly_violation_rate)
            cal_weights.append(int(chunk_orig.numel()))

            # Task 2: Liquidity stress (overall + per-horizon + GEX regime split)
            liq_pred = out["liquidity_pred"].float()
            liq_true = batch["future_liquidity_targets"].float()
            per_win_liq_sq = (liq_pred - liq_true).square().mean(dim=(1, 2)).cpu().numpy()
            win_liq_sq_list.append(per_win_liq_sq.astype(np.float64))

            rv_pred_list.append(liq_pred[:, :, 0].cpu().numpy())
            rv_true_list.append(liq_true[:, :, 0].cpu().numpy())
            spd_pred_list.append(liq_pred[:, :, 1].cpu().numpy())
            spd_true_list.append(liq_true[:, :, 1].cpu().numpy())

            stress_pred_list.append(liq_pred.mean(dim=(1, 2)).cpu().numpy())
            stress_true_list.append(liq_true.mean(dim=(1, 2)).cpu().numpy())

            cur_gex = batch["context_micro"][:, -1, :, 6].float().mean(dim=-1).cpu().numpy()
            gex_sign_list.append(cur_gex)

            if "z_ctx" in out:
                z_f = out["z_ctx"].detach().float()
                z_norm_list.append(z_f.norm(dim=-1).cpu().numpy())
                z_ctx_list.append(z_f.cpu())

            # Diagnostic only, computed after causal prediction on the same
            # checkpoint, origins and masks as rho. No target enters inference.
            if isinstance(model, NAVLAWJEPA):
                with torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
                ):
                    target = model.encode_targets(
                        batch["future_surface"][:, -1:], batch["future_micro"][:, -1:]
                    )
                innovations.append((target[:, 0].float() - out["z_ctx"].float()).detach().cpu())

        # Simulated hedging at the feasible rebalancing stride.
        hedge_rmse, hedge_cvar, hedge_cost, hedge_n, hedge_sq_arr = _evaluate_real_price_hedging(
            model,
            test_batcher,
            grid=surf_grid,
            device=device,
            use_bf16=use_bf16,
            episode_len=hedge_episode_len,
            step_stride=hedge_step_stride,
            max_paths=max_hedge_paths,
        )

    if was_training:
        model.train()

    rv_p = np.concatenate(rv_pred_list, axis=0)
    rv_t = np.concatenate(rv_true_list, axis=0)
    spd_p = np.concatenate(spd_pred_list, axis=0)
    spd_t = np.concatenate(spd_true_list, axis=0)
    st_p = np.concatenate(stress_pred_list, axis=0)
    st_t = np.concatenate(stress_true_list, axis=0)
    gex_arr = np.concatenate(gex_sign_list, axis=0)

    stress_q90 = float(np.quantile(st_t, 0.90))
    tail_labels = (st_t >= stress_q90).astype(np.int64)

    neg_m = gex_arr < 0.0
    pos_m = ~neg_m

    def _subset_stats(mask: np.ndarray) -> tuple[float, float, float, int]:
        cnt = int(mask.sum())
        if cnt == 0:
            return 0.0, 0.0, 0.5, 0
        r_rmse = float(np.sqrt(np.mean((rv_p[mask] - rv_t[mask]) ** 2)))
        s_rmse = float(np.sqrt(np.mean((spd_p[mask] - spd_t[mask]) ** 2)))
        auc = binary_auroc(st_p[mask], tail_labels[mask])
        return r_rmse, s_rmse, auc, cnt

    neg_rv_rmse, neg_spd_rmse, neg_auc, neg_cnt = _subset_stats(neg_m)
    pos_rv_rmse, pos_spd_rmse, pos_auc, pos_cnt = _subset_stats(pos_m)

    iv_by_h = {
        lbl: math.sqrt(h_iv_sq_sum[hi] / max(h_iv_cnt[hi], 1.0)) for hi, lbl in enumerate(h_labels)
    }
    rv_by_h = {
        lbl: float(np.sqrt(np.mean((rv_p[:, hi] - rv_t[:, hi]) ** 2)))
        for hi, lbl in enumerate(h_labels)
    }
    spd_by_h = {
        lbl: float(np.sqrt(np.mean((spd_p[:, hi] - spd_t[:, hi]) ** 2)))
        for hi, lbl in enumerate(h_labels)
    }

    total_w = float(sum(cal_weights)) or 1.0
    cal_arb_pct = 100.0 * sum(v * w for v, w in zip(cal_viols, cal_weights, strict=True)) / total_w
    bfly_arb_pct = (
        100.0 * sum(v * w for v, w in zip(bfly_viols, cal_weights, strict=True)) / total_w
    )

    stress_rho: float | None = None
    if z_norm_list:
        z_norms = np.concatenate(z_norm_list, axis=0)
        stress_mag = np.abs(rv_t).mean(axis=1) + np.abs(spd_t).mean(axis=1)
        stress_rho = spearman_rank_corr(z_norms, stress_mag)

    repr_rank: float | None = None
    mean_r: float | None = None
    eta_mu: float | None = None
    z_probe_rv_r2: float | None = None
    z_probe_spread_r2: float | None = None
    z_probe_tail_auroc: float | None = None
    if z_ctx_list:
        z_all = torch.cat(z_ctx_list, dim=0).double()
        sv_z = torch.linalg.svdvals(z_all - z_all.mean(0))
        prob_z = sv_z / sv_z.sum().clamp_min(1e-12)
        repr_rank = (
            float(torch.exp(-torch.special.xlogy(prob_z, prob_z).sum())) if sv_z.sum() > 0 else 0.0
        )
        mean_r = float(z_all.norm(dim=-1).mean().item())
        mean_sq_norm = float(z_all.square().sum(dim=-1).mean().item())
        mean_vec_sq = float(z_all.mean(dim=0).square().sum().item())
        eta_mu = mean_vec_sq / max(mean_sq_norm, 1e-12)
        if train_batcher is not None:
            with torch.random.fork_rng(devices=fork_devices):
                torch.manual_seed(eval_seed + 101)
                z_probe_rv_r2, z_probe_spread_r2, z_probe_tail_auroc = _fit_and_score_z_probe(
                    model,
                    train_batcher,
                    z_all,
                    rv_t,
                    spd_t,
                    tail_labels,
                    batch_size=batch_size,
                    max_probe_train_windows=min(max_eval_windows * 2, 4096),
                    eval_seed=eval_seed,
                    use_bf16=use_bf16,
                    device=device,
                )

    innovation_rank = None
    if innovations:
        delta = torch.cat(innovations).double()
        sv = torch.linalg.svdvals(delta - delta.mean(0))
        prob = sv / sv.sum().clamp_min(1e-12)
        innovation_rank = (
            float(torch.exp(-torch.special.xlogy(prob, prob).sum())) if sv.sum() > 0 else 0.0
        )

    metrics = BenchmarkMetrics(
        name=name,
        family=family,
        trainable_params=count_parameters(model, trainable_only=True),
        n_eval_windows=n_win,
        iv_rmse_pct=math.sqrt(total_iv_sq_sum / max(total_iv_cnt, 1.0)),
        log_w_mae=total_log_w_abs_sum / max(total_iv_cnt, 1.0),
        masked_ctx_iv_rmse_pct=math.sqrt(masked_ctx_sq_sum / max(masked_ctx_cnt, 1.0)),
        cal_arb_pct=cal_arb_pct,
        bfly_arb_pct=bfly_arb_pct,
        rv_rmse=float(np.sqrt(np.mean((rv_p - rv_t) ** 2))),
        rv_r2=_r2_score(rv_p, rv_t),
        spread_rmse=float(np.sqrt(np.mean((spd_p - spd_t) ** 2))),
        spread_r2=_r2_score(spd_p, spd_t),
        tail_stress_auroc=binary_auroc(st_p, tail_labels),
        neg_gex_rv_rmse=neg_rv_rmse,
        neg_gex_spread_rmse=neg_spd_rmse,
        neg_gex_tail_auroc=neg_auc,
        neg_gex_count=neg_cnt,
        pos_gex_rv_rmse=pos_rv_rmse,
        pos_gex_spread_rmse=pos_spd_rmse,
        pos_gex_tail_auroc=pos_auc,
        pos_gex_count=pos_cnt,
        hedge_pnl_rmse=hedge_rmse,
        hedge_cvar_95=hedge_cvar,
        hedge_spread_cost=hedge_cost,
        hedge_paths=hedge_n,
        iv_rmse_by_horizon_pct=iv_by_h,
        rv_rmse_by_horizon=rv_by_h,
        spread_rmse_by_horizon=spd_by_h,
        stress_norm_rho=stress_rho,
        innovation_rank=innovation_rank,
        repr_rank=repr_rank,
        mean_r=mean_r,
        eta_mu=eta_mu,
        z_probe_rv_r2=z_probe_rv_r2,
        z_probe_spread_r2=z_probe_spread_r2,
        z_probe_tail_auroc=z_probe_tail_auroc,
    )

    return EvaluationBundle(
        metrics=metrics,
        window_iv_sq_err=np.concatenate(win_iv_sq_list, axis=0),
        window_iv_sq_by_horizon={
            lbl: np.concatenate(arrs, axis=0) for lbl, arrs in win_iv_sq_h_lists.items()
        },
        window_liq_sq_err=np.concatenate(win_liq_sq_list, axis=0),
        path_hedge_sq_pnl=hedge_sq_arr,
    )


def _split_fold_sizes(n_items: int, n_folds: int = 4) -> tuple[int, ...]:
    if n_items <= 0:
        return ()
    k = max(1, min(n_folds, n_items))
    base = n_items // k
    rem = n_items % k
    return tuple(base + (1 if i < rem else 0) for i in range(k))


def compare_against_primary(
    primary: EvaluationBundle,
    comparators: Sequence[EvaluationBundle],
    *,
    block_len: int = 15,
    n_replicates: int = 10_000,
    n_folds: int = 4,
    seed: int = 13,
) -> list[PairwiseBootstrapReport]:
    """Run paired C++20 moving-block bootstrap + Holm-Bonferroni correction vs primary model.

    Positive ``mean_diff`` means comparator has HIGHER error than primary (i.e. primary wins).
    Tests condition on fitted checkpoints. IV compares per-window MSE on
    windows with observations. Block lengths count sampled windows or paths,
    not elapsed time. Keep at least two blocks in every fold.
    """
    if min(block_len, n_folds, n_replicates) < 1:
        raise ValueError("Bootstrap counts must be positive")
    metric_arrays: list[tuple[str, Any]] = [
        ("iv_sq_err", lambda b: b.window_iv_sq_err),
        ("liq_sq_err", lambda b: b.window_liq_sq_err),
        ("hedge_sq_pnl", lambda b: b.path_hedge_sq_pnl),
    ]
    for h_lbl in primary.window_iv_sq_by_horizon:
        metric_arrays.append(
            (f"iv_sq_err_{h_lbl}", lambda b, k=h_lbl: b.window_iv_sq_by_horizon[k])
        )

    reports: list[PairwiseBootstrapReport] = []
    for m_idx, (metric_name, getter) in enumerate(metric_arrays):
        p_arr = getter(primary)
        if not metric_name.startswith("iv_sq_err") and not np.isfinite(p_arr).all():
            raise ValueError(f"Nonfinite primary errors for {metric_name}")
        observed = np.isfinite(p_arr)
        # Hedge episodes are different sampling units from forecast origins.
        # A tiny hedge panel cannot identify sampling uncertainty at this block length.
        block = min(15, block_len) if metric_name == "hedge_sq_pnl" else block_len
        if metric_name == "hedge_sq_pnl" and observed.sum() < 2 * block:
            continue
        if observed.sum() < 4:
            continue
        raw_results: list[tuple[str, Any]] = []
        raw_p_map: dict[str, float] = {}
        for c_idx, comp in enumerate(comparators):
            if comp.metrics.name == primary.metrics.name:
                continue
            c_arr = getter(comp)
            if c_arr.shape != p_arr.shape or not np.array_equal(np.isfinite(c_arr), observed):
                raise ValueError(f"Unpaired errors for {metric_name}: {comp.metrics.name}")
            diffs = c_arr[observed] - p_arr[observed]
            eff_folds = min(n_folds, max(1, diffs.size // (2 * block)))
            folds = _split_fold_sizes(diffs.size, n_folds=eff_folds)
            res = moving_block_bootstrap_fast(
                diffs,
                folds,
                block_len=min(block, min(folds) // 2),
                n_replicates=n_replicates,
                seed=seed + 101 * m_idx + 17 * c_idx,
            )
            raw_results.append((comp.metrics.name, res))
            raw_p_map[comp.metrics.name] = res.p_two_sided

        holm_map = holm_bonferroni(raw_p_map)
        for comp_name, res in raw_results:
            reports.append(
                PairwiseBootstrapReport(
                    metric=metric_name,
                    primary_name=primary.metrics.name,
                    comparator_name=comp_name,
                    mean_diff=res.mean,
                    ci_lo=res.ci_lo,
                    ci_hi=res.ci_hi,
                    p_raw=res.p_two_sided,
                    p_holm=holm_map[comp_name],
                    backend=res.backend,
                    observations=int(observed.sum()),
                    block_length=min(block, min(folds) // 2),
                    fold_sizes=folds,
                    replicates=n_replicates,
                )
            )
    return reports


def _strip_seed_suffix(name: str) -> str:
    """Normalize run names like ``.../v2_primary_seed13`` -> ``v2_primary`` for seed grouping."""
    base = name.split("/")[0] if "/" in name else name
    return re.sub(r"_seed\d+$", "", base)


def aggregate_multiseed_bundles(bundles: Sequence[EvaluationBundle]) -> list[dict[str, Any]]:
    """Aggregate multi-seed runs (>=2 seeds sharing one base config) into mean +/- std summaries."""
    groups: dict[str, list[BenchmarkMetrics]] = {}
    for b in bundles:
        m = b.metrics
        stem = _strip_seed_suffix(m.name)
        if stem != (m.name.split("/")[0] if "/" in m.name else m.name):
            groups.setdefault(stem, []).append(m)

    summary: list[dict[str, Any]] = []
    metric_fields = (
        "iv_rmse_pct",
        "cal_arb_pct",
        "bfly_arb_pct",
        "rv_rmse",
        "rv_r2",
        "spread_rmse",
        "spread_r2",
        "tail_stress_auroc",
        "hedge_pnl_rmse",
        "hedge_cvar_95",
        "innovation_rank",
        "stress_norm_rho",
    )
    for stem, items in groups.items():
        if len(items) < 2:
            continue
        row: dict[str, Any] = {
            "group": stem,
            "n_seeds": len(items),
            "members": [x.name for x in items],
        }
        for mf in metric_fields:
            if any(getattr(x, mf) is None for x in items):
                continue
            vals = np.asarray([float(getattr(x, mf)) for x in items], dtype=np.float64)
            row[f"{mf}_mean"] = float(vals.mean())
            row[f"{mf}_std"] = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
        summary.append(row)
    return summary


def format_benchmark_markdown(
    bundles: Sequence[EvaluationBundle],
    comparisons: Sequence[PairwiseBootstrapReport] = (),
    *,
    per_asset_metrics: dict[str, list[BenchmarkMetrics]] | None = None,
) -> str:
    """Format ASCII-safe camera-ready Markdown benchmark tables across all 4 tasks + horizons."""
    lines: list[str] = []
    lines.append("# NAVL-AW-JEPA Out-of-Sample Benchmark Tables")
    lines.append("")
    lines.append("## Table 1: IV forecasts, grid violations and simulated Delta-Vega hedging")
    lines.append("")
    lines.append(
        "| Model | Family | Params | IV RMSE (%) | Log-w MAE | Masked IV RMSE (%) "
        "| Cal Arb (%) | Bfly Arb (%) | Hedge RMSE | Hedge CVaR-95 | Spread Cost |"
    )
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for b in bundles:
        m = b.metrics
        lines.append(
            f"| {m.name} | {m.family} | {m.trainable_params:,} | {m.iv_rmse_pct:.3f} | "
            f"{m.log_w_mae:.4f} | {m.masked_ctx_iv_rmse_pct:.3f} | {m.cal_arb_pct:.2f} | "
            f"{m.bfly_arb_pct:.2f} | {m.hedge_pnl_rmse:.4f} | {m.hedge_cvar_95:.4f} | "
            f"{m.hedge_spread_cost:.4f} |"
        )

    # Table 1b: Per-Horizon Disaggregated Surface IV RMSE & Liquidity RV RMSE
    if bundles and bundles[0].metrics.iv_rmse_by_horizon_pct:
        h_keys = list(bundles[0].metrics.iv_rmse_by_horizon_pct.keys())
        lines.append("")
        lines.append("## Table 1b: Per-Horizon Breakdown (Surface IV RMSE % & Realized-Vol RMSE)")
        lines.append("")
        iv_cols = " | ".join(f"IV {hk} (%)" for hk in h_keys)
        rv_cols = " | ".join(f"RV {hk}" for hk in h_keys)
        align = " | ".join(["---:"] * (2 * len(h_keys)))
        lines.append(f"| Model | {iv_cols} | {rv_cols} |")
        lines.append(f"| :--- | {align} |")
        for b in bundles:
            m = b.metrics
            iv_vals = " | ".join(f"{m.iv_rmse_by_horizon_pct.get(hk, 0.0):.3f}" for hk in h_keys)
            rv_vals = " | ".join(f"{m.rv_rmse_by_horizon.get(hk, 0.0):.4f}" for hk in h_keys)
            lines.append(f"| {m.name} | {iv_vals} | {rv_vals} |")

    lines.append("")
    lines.append("## Table 2: Cross-Modal Liquidity Stress & Negative-GEX vs Nonnegative-GEX Split")
    lines.append("")
    lines.append(
        "| Model | RV RMSE | RV R^2 | Spread RMSE | Spread R^2 | Tail AUROC "
        "| Neg-GEX RV | Neg-GEX AUROC | Nonneg-GEX RV | Nonneg-GEX AUROC | Stress-Norm rho |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for b in bundles:
        m = b.metrics
        rho_str = f"{m.stress_norm_rho:+.3f}" if m.stress_norm_rho is not None else "--"
        lines.append(
            f"| {m.name} | {m.rv_rmse:.4f} | {m.rv_r2:+.3f} | {m.spread_rmse:.4f} | "
            f"{m.spread_r2:+.3f} | {m.tail_stress_auroc:.3f} | {m.neg_gex_rv_rmse:.4f} | "
            f"{m.neg_gex_tail_auroc:.3f} | {m.pos_gex_rv_rmse:.4f} | "
            f"{m.pos_gex_tail_auroc:.3f} | {rho_str} |"
        )

    if any(b.metrics.repr_rank is not None for b in bundles):
        lines.append("")
        lines.append(
            "## Table 2b: Latent Representation Geometry & Frozen-z Linear Probe (No HAR Skip)"
        )
        lines.append("")
        lines.append(
            "| Model | Repr Rank | Innov Rank | Mean ||z|| | eta_mu "
            "| Stress rho | Probe RV R^2 | Probe Spd R^2 | Probe AUROC |"
        )
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for b in bundles:
            m = b.metrics
            if m.repr_rank is None:
                continue
            inn_s = f"{m.innovation_rank:.2f}" if m.innovation_rank is not None else "--"
            mr_s = f"{m.mean_r:.2f}" if m.mean_r is not None else "--"
            eta_s = f"{m.eta_mu:.3f}" if m.eta_mu is not None else "--"
            rho_s = f"{m.stress_norm_rho:+.3f}" if m.stress_norm_rho is not None else "--"
            prv_s = f"{m.z_probe_rv_r2:+.3f}" if m.z_probe_rv_r2 is not None else "--"
            psp_s = f"{m.z_probe_spread_r2:+.3f}" if m.z_probe_spread_r2 is not None else "--"
            pau_s = f"{m.z_probe_tail_auroc:.3f}" if m.z_probe_tail_auroc is not None else "--"
            lines.append(
                f"| {m.name} | {m.repr_rank:.2f} | {inn_s} | {mr_s} | {eta_s} | "
                f"{rho_s} | {prv_s} | {psp_s} | {pau_s} |"
            )

    if comparisons:
        lines.append("")
        lines.append(
            "## Table 3: Paired C++20 Moving-Block Bootstrap & Holm-Bonferroni Significance"
        )
        lines.append("")
        lines.append(
            "Tests condition on the named fitted checkpoints. Holm correction is per metric. "
            "IV tests use equal weight per observed window. Positive differences favor the primary."
        )
        lines.append("")
        lines.append(
            "| Metric | Primary | Comparator | Diff (Comp - Primary) "
            "| 95% CI | p (raw) | p (Holm) | Backend |"
        )
        lines.append("| :--- | :--- | :--- | ---: | :--- | ---: | ---: | :--- |")
        for c in comparisons:
            lines.append(
                f"| {c.metric} | {c.primary_name} | {c.comparator_name} | "
                f"{c.mean_diff:+.5f} | [{c.ci_lo:+.5f}, {c.ci_hi:+.5f}] | "
                f"{c.p_raw:.4g} | {c.p_holm:.4g} | {c.backend} |"
            )

    ms_rows = aggregate_multiseed_bundles(bundles)
    if ms_rows:
        lines.append("")
        lines.append("## Table 4: Multi-Seed Aggregate Summary (Mean +/- Std across Seeds)")
        lines.append("")
        lines.append(
            "| Model Group | Seeds | IV RMSE (%) | Cal/Bfly Arb (%) | RV R^2 "
            "| Spread R^2 | Tail AUROC | Hedge RMSE | Hedge CVaR-95 |"
        )
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in ms_rows:
            lines.append(
                f"| {r['group']} | {r['n_seeds']} | "
                f"{r['iv_rmse_pct_mean']:.3f} +/- {r['iv_rmse_pct_std']:.3f} | "
                f"{r['cal_arb_pct_mean']:.2f} / {r['bfly_arb_pct_mean']:.2f} | "
                f"{r['rv_r2_mean']:+.3f} +/- {r['rv_r2_std']:.3f} | "
                f"{r['spread_r2_mean']:+.3f} +/- {r['spread_r2_std']:.3f} | "
                f"{r['tail_stress_auroc_mean']:.3f} +/- {r['tail_stress_auroc_std']:.3f} | "
                f"{r['hedge_pnl_rmse_mean']:.4f} +/- {r['hedge_pnl_rmse_std']:.4f} | "
                f"{r['hedge_cvar_95_mean']:.4f} +/- {r['hedge_cvar_95_std']:.4f} |"
            )

    if per_asset_metrics and len(per_asset_metrics) > 1:
        lines.append("")
        lines.append("## Table 5: Per-Asset Out-of-Sample Generalization Breakdown")
        lines.append("")
        lines.append(
            "| Asset | Model | Windows | IV RMSE (%) | Cal/Bfly Arb (%) "
            "| RV R^2 | Spread R^2 | Tail AUROC | Hedge RMSE |"
        )
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for asset_name, m_list in per_asset_metrics.items():
            for m in m_list:
                lines.append(
                    f"| {asset_name} | {m.name} | {m.n_eval_windows} | "
                    f"{m.iv_rmse_pct:.3f} | {m.cal_arb_pct:.2f} / {m.bfly_arb_pct:.2f} | "
                    f"{m.rv_r2:+.3f} | {m.spread_r2:+.3f} | {m.tail_stress_auroc:.3f} | "
                    f"{m.hedge_pnl_rmse:.4f} |"
                )

    lines.append("")
    return "\n".join(lines)


def _tex_escape(text: str) -> str:
    return text.replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%")


def format_benchmark_latex(
    bundles: Sequence[EvaluationBundle],
    comparisons: Sequence[PairwiseBootstrapReport] = (),
    *,
    per_asset_metrics: dict[str, list[BenchmarkMetrics]] | None = None,
) -> str:
    """Format camera-ready booktabs LaTeX tables ready for direct manuscript inclusion."""
    lines: list[str] = []
    lines.append("% Auto-generated by fin_jepa.eval.benchmark (requires \\usepackage{booktabs})")
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append(
        "\\caption{Out-of-Sample Volatility Surface, Static No-Arbitrage, and Delta--Vega Hedging.}"
    )
    lines.append("\\label{tab:surface_hedging}")
    lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.append("\\begin{tabular}{lrrrrrrrr}")
    lines.append("\\toprule")
    lines.append(
        "Model & Params & IV RMSE (\\%) & Log-$w$ MAE & Mask IV (\\%) & "
        "Cal Arb (\\%) & Bfly Arb (\\%) & Hedge RMSE & CVaR-95 \\\\"
    )
    lines.append("\\midrule")
    for b in bundles:
        m = b.metrics
        lines.append(
            f"{_tex_escape(m.name)} & {m.trainable_params:,} & {m.iv_rmse_pct:.3f} & "
            f"{m.log_w_mae:.4f} & {m.masked_ctx_iv_rmse_pct:.3f} & {m.cal_arb_pct:.2f} & "
            f"{m.bfly_arb_pct:.2f} & {m.hedge_pnl_rmse:.4f} & {m.hedge_cvar_95:.4f} \\\\"
        )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}}")
    lines.append("\\end{table}")

    if bundles and bundles[0].metrics.iv_rmse_by_horizon_pct:
        h_keys = list(bundles[0].metrics.iv_rmse_by_horizon_pct.keys())
        col_spec = "l" + "r" * (2 * len(h_keys))
        iv_hdr = " & ".join(f"IV {hk} (\\%)" for hk in h_keys)
        rv_hdr = " & ".join(f"RV {hk}" for hk in h_keys)
        lines.append("")
        lines.append("\\begin{table}[t]")
        lines.append("\\centering")
        lines.append(
            "\\caption{Per-Horizon Implied Volatility RMSE (\\%) and Realized-Volatility RMSE.}"
        )
        lines.append("\\label{tab:per_horizon}")
        lines.append("\\resizebox{\\textwidth}{!}{%")
        lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
        lines.append("\\toprule")
        lines.append(f"Model & {iv_hdr} & {rv_hdr} \\\\")
        lines.append("\\midrule")
        for b in bundles:
            m = b.metrics
            iv_v = " & ".join(f"{m.iv_rmse_by_horizon_pct.get(hk, 0.0):.3f}" for hk in h_keys)
            rv_v = " & ".join(f"{m.rv_rmse_by_horizon.get(hk, 0.0):.4f}" for hk in h_keys)
            lines.append(f"{_tex_escape(m.name)} & {iv_v} & {rv_v} \\\\")
        lines.append("\\bottomrule")
        lines.append("\\end{tabular}}")
        lines.append("\\end{table}")

    lines.append("")
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\caption{Liquidity stress forecasts by GEX sign (negative vs. nonnegative).}")
    lines.append("\\label{tab:liquidity_gex}")
    lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.append("\\begin{tabular}{lrrrrrrrr}")
    lines.append("\\toprule")
    lines.append(
        "Model & RV RMSE & RV $R^2$ & Spd RMSE & Tail AUROC & "
        "Neg-GEX RV & Neg-GEX AUROC & Nonneg-GEX RV & Stress $\\rho$ \\\\"
    )
    lines.append("\\midrule")
    for b in bundles:
        m = b.metrics
        rho_s = f"{m.stress_norm_rho:+.3f}" if m.stress_norm_rho is not None else "--"
        lines.append(
            f"{_tex_escape(m.name)} & {m.rv_rmse:.4f} & {m.rv_r2:+.3f} & {m.spread_rmse:.4f} & "
            f"{m.tail_stress_auroc:.3f} & {m.neg_gex_rv_rmse:.4f} & "
            f"{m.neg_gex_tail_auroc:.3f} & {m.pos_gex_rv_rmse:.4f} & {rho_s} \\\\"
        )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}}")
    lines.append("\\end{table}")

    if comparisons:
        lines.append("")
        lines.append("\\begin{table}[t]")
        lines.append("\\centering")
        lines.append(
            "\\caption{Paired moving-block bootstrap conditional on "
            + _tex_escape(comparisons[0].primary_name)
            + ". Holm correction within each metric.}"
        )
        lines.append("\\label{tab:bootstrap}")
        lines.append("\\begin{tabular}{lllrrr}")
        lines.append("\\toprule")
        lines.append(
            "Metric & Comparator & 95\\% CI & Mean Diff & "
            "$p_{\\text{raw}}$ & $p_{\\text{Holm}}$ \\\\"
        )
        lines.append("\\midrule")
        for c in comparisons:
            lines.append(
                f"{_tex_escape(c.metric)} & {_tex_escape(c.comparator_name)} & "
                f"[{c.ci_lo:+.4f}, {c.ci_hi:+.4f}] & {c.mean_diff:+.4f} & "
                f"{c.p_raw:.4g} & {c.p_holm:.4g} \\\\"
            )
        lines.append("\\bottomrule")
        lines.append("\\end{tabular}")
        lines.append("\\end{table}")

    ms_rows = aggregate_multiseed_bundles(bundles)
    if ms_rows:
        lines.append("")
        lines.append("\\begin{table}[t]")
        lines.append("\\centering")
        lines.append("\\caption{Multi-Seed Summary (Mean $\\pm$ Std across Independent Seeds).}")
        lines.append("\\label{tab:multiseed}")
        lines.append("\\resizebox{\\textwidth}{!}{%")
        lines.append("\\begin{tabular}{lrrrrrr}")
        lines.append("\\toprule")
        lines.append(
            "Model Group & Seeds & IV RMSE (\\%) & RV $R^2$ & Spd $R^2$ "
            "& Tail AUROC & Hedge RMSE \\\\"
        )
        lines.append("\\midrule")
        for r in ms_rows:
            lines.append(
                f"{_tex_escape(str(r['group']))} & {r['n_seeds']} & "
                f"${r['iv_rmse_pct_mean']:.3f} \\pm {r['iv_rmse_pct_std']:.3f}$ & "
                f"${r['rv_r2_mean']:+.3f} \\pm {r['rv_r2_std']:.3f}$ & "
                f"${r['spread_r2_mean']:+.3f} \\pm {r['spread_r2_std']:.3f}$ & "
                f"${r['tail_stress_auroc_mean']:.3f} \\pm {r['tail_stress_auroc_std']:.3f}$ & "
                f"${r['hedge_pnl_rmse_mean']:.4f} \\pm {r['hedge_pnl_rmse_std']:.4f}$ \\\\"
            )
        lines.append("\\bottomrule")
        lines.append("\\end{tabular}}")
        lines.append("\\end{table}")

    if per_asset_metrics and len(per_asset_metrics) > 1:
        lines.append("")
        lines.append("\\begin{table}[t]")
        lines.append("\\centering")
        lines.append("\\caption{Per-Asset Out-of-Sample Generalization Breakdown.}")
        lines.append("\\label{tab:per_asset}")
        lines.append("\\resizebox{\\textwidth}{!}{%")
        lines.append("\\begin{tabular}{llrrrrr}")
        lines.append("\\toprule")
        lines.append("Asset & Model & IV RMSE (\\%) & RV $R^2$ & Spd $R^2$ & AUROC & Hedge \\\\")
        lines.append("\\midrule")
        for asset_name, m_list in per_asset_metrics.items():
            for m in m_list:
                lines.append(
                    f"{_tex_escape(asset_name)} & {_tex_escape(m.name)} & "
                    f"{m.iv_rmse_pct:.3f} & {m.rv_r2:+.3f} & {m.spread_r2:+.3f} & "
                    f"{m.tail_stress_auroc:.3f} & {m.hedge_pnl_rmse:.4f} \\\\"
                )
        lines.append("\\bottomrule")
        lines.append("\\end{tabular}}")
        lines.append("\\end{table}")

    lines.append("")
    return "\n".join(lines)
