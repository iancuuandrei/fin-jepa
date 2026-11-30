"""End-to-end tests for NAVL-AW-JEPA presets, ablations, transcoder, hedging, and $0 data tools."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from fin_jepa.data.crypto_free import (
    BinanceArchiveSpec,
    build_binance_vision_urls,
    build_deribit_trade_plan,
)
from fin_jepa.data.databento_estimator import (
    build_default_zero_dollar_plan,
    estimate_databento_plan,
)
from fin_jepa.data.synthetic import SyntheticVolLiquidityDataset
from fin_jepa.eval.hedging import evaluate_delta_vega_hedging
from fin_jepa.models.navl_aw_jepa import MODEL_PRESETS, NAVLAWJEPA, count_parameters
from fin_jepa.models.transcoder import JumpReLUTemporalTranscoder
from fin_jepa.surface.no_arbitrage import static_arbitrage_diagnostics


def test_scaling_presets_monotonic_and_base_near_8m() -> None:
    counts = {
        name: count_parameters(NAVLAWJEPA(cfg), trainable_only=True)
        for name, cfg in MODEL_PRESETS.items()
    }
    assert counts["tiny"] < counts["small_2m"] < counts["base_8m"] < counts["large_24m"]
    assert 5_000_000 <= counts["base_8m"] <= 12_000_000


@pytest.mark.parametrize(
    ("regularizer", "transition_loss", "modality_mode"),
    [
        ("polar_reg", "ou_gmm", "multimodal"),
        ("polar_reg", "aw2", "multimodal"),
        ("sig_reg", "mse", "multimodal"),
        ("rdm_reg", "w2", "multimodal"),
        ("none", "aw2", "surface_only"),
        ("polar_reg", "aw2", "micro_only"),
    ],
)
def test_navl_aw_jepa_all_ablation_modes_and_zero_arbitrage(
    regularizer: str,
    transition_loss: str,
    modality_mode: str,
) -> None:
    torch.manual_seed(13)
    cfg = dataclasses.replace(
        MODEL_PRESETS["tiny"],
        regularizer=regularizer,
        transition_loss=transition_loss,
        modality_mode=modality_mode,
    )
    model = NAVLAWJEPA(cfg)
    ds = SyntheticVolLiquidityDataset(num_samples=8, context_steps=4, horizons=(1, 4, 15, 60))
    batch = {k: torch.stack([ds[i][k] for i in range(6)], dim=0) for k in ds[0]}

    out = model(
        batch["context_surface"],
        batch["context_micro"],
        batch["future_surface"],
        batch["future_micro"],
        surface_mask=batch["surface_mask"],
        future_liquidity_targets=batch["future_liquidity_targets"],
    )
    assert torch.isfinite(out["loss"])
    # Completely monotone propagator kernel must be positive & non-increasing in horizon
    kernel = out["propagator_kernel"]
    assert bool((kernel > 0).all())
    assert bool((torch.diff(kernel, dim=-1) <= 1e-6).all())
    assert bool((out["critical_slowing_rate"] > 0).all())

    # Decoded future surface must satisfy 0.00% static arbitrage
    arb = static_arbitrage_diagnostics(
        out["w_fut_hat"], model.grid.k_tensor(), model.grid.tau_tensor()
    )
    assert arb.calendar_violation_rate == 0.0
    assert arb.butterfly_violation_rate == 0.0

    out["loss"].backward()
    model.update_ema()


def test_jump_relu_temporal_transcoder_sparsity_and_ste_gradients() -> None:
    torch.manual_seed(23)
    transcoder = JumpReLUTemporalTranscoder(d_lat=32, expansion=16, l0_weight=1e-2)
    z_t = torch.randn(32, 32)
    z_pred = torch.randn(32, 32)
    z_emp = torch.randn(32, 32)

    out = transcoder(z_t, z_pred, z_emp)
    assert torch.isfinite(out["loss"])
    assert 0.0 <= float(out["sparsity_fraction"].item()) <= 1.0
    out["loss"].backward()
    assert transcoder.w_enc.weight.grad is not None
    assert transcoder.log_threshold.grad is not None
    assert torch.isfinite(transcoder.log_threshold.grad).all()


def test_real_price_delta_vega_hedging_evaluator() -> None:
    torch.manual_seed(31)
    b, t = 16, 20
    spot = 100.0 * torch.exp(torch.cumsum(0.005 * torch.randn(b, t), dim=-1))
    real_iv = torch.full((b, t), 0.25)
    pred_iv = real_iv + 0.01 * torch.randn(b, t)
    strike = torch.full((b,), 100.0)
    tau = torch.linspace(30.0 / 365.0, 10.0 / 365.0, t).unsqueeze(0).expand(b, t)
    half_spread = torch.full((b, t), 0.02)

    report = evaluate_delta_vega_hedging(spot, real_iv, pred_iv, strike, tau, half_spread)
    assert report.mean_spread_cost > 0.0
    assert report.pnl_std >= 0.0
    assert report.cvar_95 <= report.mean_pnl


def test_zero_dollar_databento_and_crypto_planners() -> None:
    reqs = build_default_zero_dollar_plan(
        symbols=("SPY", "QQQ", "NVDA"),
        start_date="2023-04-01",
        end_date="2025-12-31",
    )
    plan = estimate_databento_plan(reqs, max_budget_usd=120.0, allow_live_api=False)
    assert len(plan.lines) == 4
    assert any(ln.request.schema == "definition" for ln in plan.lines)
    assert any(ln.request.schema == "bbo-1s" for ln in plan.lines)
    assert plan.total_usd > 0.0
    assert plan.within_budget is True
    assert plan.live_verified is False

    urls = build_binance_vision_urls(
        BinanceArchiveSpec(start_date="2024-01-01", end_date="2024-01-03")
    )
    assert len(urls) == 3 * 2 * 3  # 3 days x 2 symbols x 3 schemas
    assert all(u.startswith("https://data.binance.vision/") for u in urls)

    deribit = build_deribit_trade_plan(start_date="2024-01-01", end_date="2024-01-02")
    assert deribit.total_chunks > 0
