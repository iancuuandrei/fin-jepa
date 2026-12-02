"""Unit & end-to-end tests for baselines, true Delta-Vega hedging, and 4-task benchmark."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from fin_jepa.data.memmap_store import GPUResidentVolLiquidityBatcher
from fin_jepa.data.synthetic import SyntheticVolLiquidityDataset
from fin_jepa.eval.benchmark import (
    binary_auroc,
    holm_bonferroni,
    spearman_rank_corr,
)
from fin_jepa.eval.hedging import evaluate_true_delta_vega_hedging
from fin_jepa.models.baselines import (
    TRANSFORMER_PRESETS,
    CalibratedSSVIBaseline,
    HARRVLinearSurfaceBaseline,
    LightGBMTabularBaseline,
    PCASurfaceVARBaseline,
    StickyStrikePersistenceBaseline,
    SupervisedSameBackboneBaseline,
    SupervisedTransformerBaseline,
    UnconstrainedMLPJEPA,
    compute_causal_har_features,
)
from fin_jepa.models.navl_aw_jepa import MODEL_PRESETS, NAVLAWJEPA, count_parameters
from fin_jepa.surface.no_arbitrage import SurfaceGrid, static_arbitrage_diagnostics


def _make_synthetic_batcher(n_steps: int = 320, seed: int = 13) -> GPUResidentVolLiquidityBatcher:
    ctx_steps = 8
    horizons = (1, 4, 15, 60)
    ds = SyntheticVolLiquidityDataset(
        num_samples=n_steps,
        context_steps=ctx_steps,
        horizons=horizons,
        sub_steps=32,
        seed=seed,
    )
    gen = torch.Generator().manual_seed(seed + 999)
    total_t = n_steps + ctx_steps + max(horizons) + 2
    surfaces = torch.stack([ds._build_surface_step(t, gen) for t in range(total_t)], dim=0)
    micro = torch.stack([ds._build_micro_step(t, gen) for t in range(total_t)], dim=0)
    obs_mask = torch.ones((total_t, ds.grid.n_k, ds.grid.n_tau), dtype=torch.float32)
    return GPUResidentVolLiquidityBatcher(
        surfaces=surfaces,
        observed_mask=obs_mask,
        micro=micro,
        spot_vol=ds.spot_vol[:total_t],
        spreads=ds.spread_series[:total_t],
        context_steps=ctx_steps,
        horizons=horizons,
        mask_ratio=0.55,
        device="cpu",
        dtype=torch.float32,
    )


def test_baseline_parameter_matching() -> None:
    """base_8m baselines must match NAVL-AW-JEPA (~9.72M); same-backbone must match bit-exact."""
    p_jepa = count_parameters(NAVLAWJEPA(MODEL_PRESETS["base_8m"]), trainable_only=True)
    p_same = count_parameters(
        SupervisedSameBackboneBaseline(MODEL_PRESETS["base_8m"]), trainable_only=True
    )
    p_trans = count_parameters(
        SupervisedTransformerBaseline(TRANSFORMER_PRESETS["base_8m"]), trainable_only=True
    )
    p_mlp = count_parameters(UnconstrainedMLPJEPA(MODEL_PRESETS["base_8m"]), trainable_only=True)
    assert p_same == p_jepa
    assert abs(p_trans - p_jepa) / p_jepa < 0.05
    assert abs(p_mlp - p_jepa) / p_jepa < 0.05


def test_sticky_strike_zero_error_on_frozen_steep_smile_with_masking() -> None:
    """Sticky-strike carry-forward must give EXACT 0.00 error on seen cells under 55% masking."""
    grid = SurfaceGrid()
    k = grid.k_tensor().view(1, 1, grid.n_k, 1)
    tau = grid.tau_tensor().view(1, 1, 1, grid.n_tau)
    # Steep smile: IV swings from ~35% ATM to >100% on deep put wing
    iv = 0.35 + 1.8 * k.abs() + 0.9 * torch.relu(-k)
    w_frozen = (iv.square() * tau).expand(32, 8, grid.n_k, grid.n_tau)
    ctx_surf = torch.zeros((32, 8, 4, grid.n_k, grid.n_tau), dtype=torch.float32)
    ctx_surf[:, :, 0] = w_frozen
    ctx_micro = torch.zeros((32, 8, 32, 8), dtype=torch.float32)

    gen = torch.Generator().manual_seed(42)
    mask = (torch.rand((32, 8, grid.n_k, grid.n_tau), generator=gen) < 0.45).float()
    seen_any = mask.sum(dim=1) > 0.5  # (32, N_k, N_tau)

    sticky = StickyStrikePersistenceBaseline(n_horizons=4, grid=grid)
    out = sticky(ctx_surf, ctx_micro, surface_mask=mask)
    w_hat = out["w_ctx_hat"]
    w_true = w_frozen[:, -1]

    iv_hat = torch.sqrt(w_hat / tau.squeeze(1)) * 100.0
    iv_true = torch.sqrt(w_true / tau.squeeze(1)) * 100.0
    # Every cell seen at least once in the 8-bar context must be reconstructed with ZERO error
    seen_max_err = float((iv_hat[seen_any] - iv_true[seen_any]).abs().max().item())
    assert seen_max_err < 1e-4
    # Even including the <1% unseen cells (linearly interpolated in k), total RMSE must be tiny
    overall_rmse = float(torch.sqrt((iv_hat - iv_true).square().mean()).item())
    assert overall_rmse < 1.5


def test_true_delta_vega_hedging_separates_vol_forecasts() -> None:
    """True Delta-Vega OTM put hedging must meaningfully separate oracle vs biased IV forecasts."""
    torch.manual_seed(7)
    b, t = 64, 13
    s0 = 100.0
    rets = torch.randn((b, t - 1)) * 0.025
    spot = torch.cat((torch.full((b, 1), s0), s0 * torch.exp(torch.cumsum(rets, dim=-1))), dim=-1)
    # Realized vol jumps negatively with spot (leverage effect / steepening skew)
    base_iv = (0.60 - 1.5 * torch.log(spot / s0)).clamp(0.25, 1.40)
    tgt_real_iv = (base_iv + 0.12).clamp(0.25, 1.60)
    hdg_real_iv = base_iv
    # Bad model predicts inverted / noisy skew
    tgt_bad_iv = (0.45 + 0.35 * torch.randn_like(tgt_real_iv)).clamp(0.20, 1.50)
    hdg_bad_iv = (0.75 + 0.25 * torch.randn_like(hdg_real_iv)).clamp(0.20, 1.50)

    dt = 1.0 / (365.0 * 24.0)
    tgt_tau = (7.0 / 365.0 - torch.arange(t) * dt).unsqueeze(0).expand(b, t)
    hdg_tau = (30.0 / 365.0 - torch.arange(t) * dt).unsqueeze(0).expand(b, t)
    u_hspd = 0.0005 * spot
    opt_ba = torch.full((b, t), 0.015)

    rep_oracle, _ = evaluate_true_delta_vega_hedging(
        spot_path=spot,
        target_real_iv=tgt_real_iv,
        target_pred_iv=tgt_real_iv,
        target_strike=torch.full((b,), s0 * math.exp(-0.10)),
        target_tau=tgt_tau,
        hedge_real_iv=hdg_real_iv,
        hedge_pred_iv=hdg_real_iv,
        hedge_strike=torch.full((b,), s0),
        hedge_tau=hdg_tau,
        underlying_half_spread=u_hspd,
        hedge_option_ba_iv_spread=opt_ba,
    )
    rep_bad, _ = evaluate_true_delta_vega_hedging(
        spot_path=spot,
        target_real_iv=tgt_real_iv,
        target_pred_iv=tgt_bad_iv,
        target_strike=torch.full((b,), s0 * math.exp(-0.10)),
        target_tau=tgt_tau,
        hedge_real_iv=hdg_real_iv,
        hedge_pred_iv=hdg_bad_iv,
        hedge_strike=torch.full((b,), s0),
        hedge_tau=hdg_tau,
        underlying_half_spread=u_hspd,
        hedge_option_ba_iv_spread=opt_ba,
    )
    assert rep_bad.rmse_hedged_pnl > rep_oracle.rmse_hedged_pnl * 1.15
    assert rep_bad.mean_spread_cost > rep_oracle.mean_spread_cost


def test_unconstrained_mlp_jepa_gradient_and_arbitrage() -> None:
    """Ablation A3 must leak zero gradient from frozen SSVI head and allow static arbitrage."""
    torch.manual_seed(13)
    batcher = _make_synthetic_batcher(n_steps=96, seed=13)
    batch = batcher.sample_batch(16, generator=torch.Generator().manual_seed(7))

    model = UnconstrainedMLPJEPA(MODEL_PRESETS["tiny"])
    torch.manual_seed(99)
    out1 = model(
        batch["context_surface"],
        batch["context_micro"],
        batch["future_surface"],
        batch["future_micro"],
        surface_mask=batch["surface_mask"],
        future_liquidity_targets=batch["future_liquidity_targets"],
    )
    out1["loss"].backward()
    for p in model.core.surface_head.parameters():
        assert not p.requires_grad
        assert p.grad is None

    grad_snapshot = [
        p.grad.detach().clone()
        for p in model.core.online_encoder.parameters()
        if p.grad is not None
    ]
    assert grad_snapshot
    with torch.no_grad():
        for p in model.core.surface_head.parameters():
            p.mul_(5.0).add_(3.0)

    model.zero_grad(set_to_none=True)
    torch.manual_seed(99)
    out2 = model(
        batch["context_surface"],
        batch["context_micro"],
        batch["future_surface"],
        batch["future_micro"],
        surface_mask=batch["surface_mask"],
        future_liquidity_targets=batch["future_liquidity_targets"],
    )
    out2["loss"].backward()
    grad_after = [
        p.grad.detach().clone()
        for p in model.core.online_encoder.parameters()
        if p.grad is not None
    ]
    assert torch.allclose(out1["loss"].detach(), out2["loss"].detach(), atol=1e-6)
    for g1, g2 in zip(grad_snapshot, grad_after, strict=True):
        assert torch.allclose(g1, g2, atol=1e-6)

    arb = static_arbitrage_diagnostics(
        out1["w_fut_hat"], model.grid.k_tensor(), model.grid.tau_tensor()
    )
    assert arb.calendar_violation_rate > 0.0 or arb.butterfly_violation_rate > 0.0


def test_classical_baselines_har_pca_ssvi_and_causality() -> None:
    """HAR-RV, PCA-VAR, Calibrated-SSVI fit cleanly on Train; HAR has zero future leakage."""
    batcher = _make_synthetic_batcher(n_steps=400, seed=19)
    splits = batcher.build_purged_walkforward_splits(
        val_fraction=0.15, test_fraction=0.15, purge_bars=70
    )

    # Verify strict causality of compute_causal_har_features
    orig_probe = splits["train"].valid_origin_indices_cpu[:16]
    f_before = compute_causal_har_features(splits["train"], orig_probe)
    max_cur_bar = int((orig_probe + (splits["train"].context_steps - 1)).max().item())
    saved_vol = batcher.spot_vol[max_cur_bar + 1 :].clone()
    batcher.spot_vol[max_cur_bar + 1 :].mul_(10.0)
    f_after = compute_causal_har_features(splits["train"], orig_probe)
    batcher.spot_vol[max_cur_bar + 1 :].copy_(saved_vol)
    assert torch.allclose(f_before, f_after, atol=0.0)

    sticky = StickyStrikePersistenceBaseline()
    har = HARRVLinearSurfaceBaseline().fit_from_batcher(splits["train"], num_samples=256, seed=13)
    pca = PCASurfaceVARBaseline().fit_from_batcher(splits["train"], num_samples=256, seed=13)
    ssvi = CalibratedSSVIBaseline().fit_from_batcher(splits["train"], num_samples=256, seed=13)

    eval_batch = splits["train"].sample_batch(64, generator=torch.Generator().manual_seed(5))
    for mod in (sticky, har, pca, ssvi):
        out = mod(
            eval_batch["context_surface"],
            eval_batch["context_micro"],
            surface_mask=eval_batch["surface_mask"],
        )
        assert out["w_ctx_hat"].shape == (64, 16, 12)
        assert out["w_fut_hat"].shape == (64, 4, 16, 12)
        assert out["liquidity_pred"].shape == (64, 4, 2)
        assert torch.isfinite(out["w_fut_hat"]).all()
        assert torch.isfinite(out["liquidity_pred"]).all()

    # Calibrated SSVI baseline must achieve 0.00% calendar & butterfly arbitrage
    out_ssvi = ssvi(
        eval_batch["context_surface"],
        eval_batch["context_micro"],
        surface_mask=eval_batch["surface_mask"],
    )
    arb = static_arbitrage_diagnostics(
        out_ssvi["w_fut_hat"], ssvi.grid.k_tensor(), ssvi.grid.tau_tensor()
    )
    assert arb.calendar_violation_rate == 0.0
    assert arb.butterfly_violation_rate == 0.0


def test_lightgbm_tabular_baseline_fit_predict_and_zero_mask_leakage() -> None:
    """LightGBM tabular baseline fits cleanly on purged Train and leaks 0 bits from masked cells."""
    batcher = _make_synthetic_batcher(n_steps=400, seed=23)
    splits = batcher.build_purged_walkforward_splits(
        val_fraction=0.15, test_fraction=0.15, purge_bars=70
    )

    gbdt = LightGBMTabularBaseline(
        n_horizons=4,
        n_factors=6,
        num_boost_round=40,
        early_stopping_rounds=10,
        n_jobs=2,
    )
    eval_batch = splits["test"].sample_batch(32, generator=torch.Generator().manual_seed(9))

    # Unfitted fallback stays finite & shaped cleanly
    out_unfit = gbdt(
        eval_batch["context_surface"],
        eval_batch["context_micro"],
        surface_mask=eval_batch["surface_mask"],
        har_features=eval_batch["context_har"],
    )
    assert out_unfit["w_fut_hat"].shape == (32, 4, 16, 12)
    assert torch.allclose(out_unfit["liquidity_pred"], torch.zeros(32, 4, 2))

    # Fit strictly on purged Train split
    gbdt.fit_from_batcher(splits["train"], num_samples=256, seed=13)
    assert gbdt.total_tree_leaves > 0

    out1 = gbdt(
        eval_batch["context_surface"],
        eval_batch["context_micro"],
        surface_mask=eval_batch["surface_mask"],
        har_features=eval_batch["context_har"],
    )
    assert out1["w_ctx_hat"].shape == (32, 16, 12)
    assert out1["w_fut_hat"].shape == (32, 4, 16, 12)
    assert out1["liquidity_pred"].shape == (32, 4, 2)
    assert torch.isfinite(out1["w_fut_hat"]).all()
    assert (out1["w_fut_hat"] > 0.0).all()
    assert torch.isfinite(out1["liquidity_pred"]).all()

    # Mutate ALL 4 channels of context_surface on masked-out cells -> ZERO bit change in outputs!
    ctx_mut = eval_batch["context_surface"].clone()
    hidden = eval_batch["surface_mask"] < 0.5  # (32, T_ctx, N_k, N_tau)
    for ch in range(ctx_mut.shape[2]):
        ctx_mut[:, :, ch][hidden] = 777.0
    out2 = gbdt(
        ctx_mut,
        eval_batch["context_micro"],
        surface_mask=eval_batch["surface_mask"],
        har_features=eval_batch["context_har"],
    )
    assert torch.allclose(out1["w_ctx_hat"], out2["w_ctx_hat"], atol=0.0)
    assert torch.allclose(out1["w_fut_hat"], out2["w_fut_hat"], atol=0.0)
    assert torch.allclose(out1["liquidity_pred"], out2["liquidity_pred"], atol=0.0)


def test_auroc_spearman_and_holm_bonferroni() -> None:
    """Statistical evaluation primitives must match exact analytical values."""
    y = np.array([0, 0, 1, 1], dtype=np.int64)
    assert math.isclose(binary_auroc(np.array([0.1, 0.2, 0.8, 0.9]), y), 1.0)
    assert math.isclose(binary_auroc(np.array([0.9, 0.8, 0.2, 0.1]), y), 0.0)
    assert math.isclose(binary_auroc(np.array([0.5, 0.5, 0.5, 0.5]), y), 0.5)

    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert math.isclose(spearman_rank_corr(x, x * 2.0 + 1.0), 1.0, abs_tol=1e-12)
    assert math.isclose(spearman_rank_corr(x, -x), -1.0, abs_tol=1e-12)

    raw_p = {"a": 0.005, "b": 0.02, "c": 0.04}
    adj = holm_bonferroni(raw_p)
    assert math.isclose(adj["a"], 0.015, abs_tol=1e-12)
    assert math.isclose(adj["b"], 0.04, abs_tol=1e-12)
    assert math.isclose(adj["c"], 0.04, abs_tol=1e-12)


def test_train_baselines_and_evaluate_benchmark_end_to_end(tmp_path: Path) -> None:
    """Full pipeline: train 4 neural arms + stale corrupt file -> evaluate all 8 models safely."""
    repo_root = Path(__file__).resolve().parents[1]
    jepa_dir = tmp_path / "jepa_ckpt"
    base_dir = tmp_path / "baseline_ckpts"
    eval_dir = tmp_path / "paper_eval"

    # 1. Train tiny NAVL-AW-JEPA primary checkpoint
    subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "colab_train_blackwell.py"),
            "--preset",
            "tiny",
            "--regularizer",
            "polar_reg",
            "--transition-loss",
            "ou_gmm",
            "--synthetic-steps",
            "420",
            "--val-fraction",
            "0.15",
            "--test-fraction",
            "0.15",
            "--purge-bars",
            "70",
            "--batch-size",
            "16",
            "--max-steps",
            "3",
            "--eval-every",
            "3",
            "--eval-batches",
            "1",
            "--log-every",
            "3",
            "--output-dir",
            str(jepa_dir),
            "--cpu",
            "--no-compile",
        ],
        check=True,
        cwd=str(repo_root),
    )

    # 2. Train Transformer (w/ resume), UnconstrainedMLPJEPA (A3), and SupervisedSameBackbone (A4)
    for model_kind, steps_seq in (
        ("transformer", [(2, []), (4, ["--resume"])]),
        ("unconstrained_mlp_jepa", [(3, [])]),
        ("supervised_same_backbone", [(3, [])]),
    ):
        for max_steps, extra in steps_seq:
            subprocess.run(
                [
                    sys.executable,
                    str(repo_root / "scripts" / "train_baselines.py"),
                    "--model",
                    model_kind,
                    "--preset",
                    "tiny",
                    "--synthetic-steps",
                    "420",
                    "--val-fraction",
                    "0.15",
                    "--test-fraction",
                    "0.15",
                    "--purge-bars",
                    "70",
                    "--batch-size",
                    "16",
                    "--max-steps",
                    str(max_steps),
                    "--eval-every",
                    "2",
                    "--eval-batches",
                    "1",
                    "--log-every",
                    "2",
                    "--output-dir",
                    str(base_dir),
                    "--cpu",
                    "--no-compile",
                    *extra,
                ],
                check=True,
                cwd=str(repo_root),
            )

    # Plant a corrupt legacy checkpoint inside base_dir to verify graceful skipping (no crash!)
    stale_dir = base_dir / "legacy_broken"
    stale_dir.mkdir(parents=True, exist_ok=True)
    (stale_dir / "stale_old_arch.best.pt").write_bytes(b"corrupt_legacy_bytes")

    # 3. Run unified paper benchmark across all 9 models (4 neural + 5 classical/tabular)
    subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "evaluate_benchmark.py"),
            "--checkpoints-dir",
            str(jepa_dir),
            str(base_dir),
            "--synthetic-steps",
            "420",
            "--val-fraction",
            "0.15",
            "--test-fraction",
            "0.15",
            "--purge-bars",
            "70",
            "--batch-size",
            "32",
            "--max-eval-windows",
            "48",
            "--max-hedge-paths",
            "8",
            "--hedge-episode-len",
            "6",
            "--hedge-step-stride",
            "12",
            "--har-fit-samples",
            "128",
            "--gbdt-fit-samples",
            "128",
            "--bootstrap-reps",
            "200",
            "--output-dir",
            str(eval_dir),
            "--cpu",
        ],
        check=True,
        cwd=str(repo_root),
    )

    results_json = eval_dir / "paper_results.json"
    tables_md = eval_dir / "paper_tables.md"
    tables_tex = eval_dir / "paper_tables.tex"
    assert results_json.exists()
    assert tables_md.exists()
    assert tables_tex.exists()

    # Verify ASCII-safe Markdown (zero Windows cp1252 print crashes!)
    md_text = tables_md.read_text(encoding="utf-8")
    md_text.encode("ascii")
    assert "Table 1b: Per-Horizon Breakdown" in md_text

    payload = json.loads(results_json.read_text(encoding="utf-8"))
    assert len(payload["skipped_checkpoints"]) == 1
    models = {m["name"]: m for m in payload["models"]}
    assert len(models) == 9
    for classical in (
        "sticky_strike_persistence",
        "har_rv_ar1_linear",
        "pca_factor_var",
        "calibrated_ssvi_ar1",
        "gbdt_lightgbm_har_pca",
    ):
        assert classical in models
    assert models["gbdt_lightgbm_har_pca"]["family"] == "baseline_tabular"

    # Verify 0.00% arbitrage on NAVL-AW-JEPA primary and Calibrated SSVI
    primary_name = payload["primary_name"]
    assert models[primary_name]["family"] == "navl_aw_jepa"
    assert models[primary_name]["cal_arb_pct"] == 0.0
    assert models[primary_name]["bfly_arb_pct"] == 0.0
    assert models["calibrated_ssvi_ar1"]["cal_arb_pct"] == 0.0
    assert models["calibrated_ssvi_ar1"]["bfly_arb_pct"] == 0.0

    # Verify per-horizon metrics, GEX split, and true Delta-Vega hedging
    for m in models.values():
        assert m["neg_gex_count"] + m["pos_gex_count"] == m["n_eval_windows"]
        assert m["hedge_paths"] >= 1
        assert set(m["iv_rmse_by_horizon_pct"].keys()) == {"5m", "20m", "75m", "5h"}
        assert set(m["rv_rmse_by_horizon"].keys()) == {"5m", "20m", "75m", "5h"}
        assert math.isfinite(m["iv_rmse_pct"])
        assert math.isfinite(m["hedge_pnl_rmse"])
        assert 0.0 <= m["tail_stress_auroc"] <= 1.0

    # Verify paired bootstrap includes both overall and per-horizon tests
    comps = payload["bootstrap_comparisons"]
    comp_metrics = {c["metric"] for c in comps}
    assert "iv_sq_err" in comp_metrics
    assert "iv_sq_err_5m" in comp_metrics
    assert "iv_sq_err_5h" in comp_metrics
    for c in comps:
        assert c["ci_lo"] <= c["ci_hi"]
        assert 0.0 <= c["p_raw"] <= c["p_holm"] <= 1.0

    tex_content = tables_tex.read_text(encoding="utf-8")
    assert "\\toprule" in tex_content
    assert "\\label{tab:per_horizon}" in tex_content
    assert "calibrated\\_ssvi\\_ar1" in tex_content

    # Verify --prefer-final & --only-subdirs filtering
    scripts_dir = str(repo_root / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from evaluate_benchmark import _discover_checkpoints

    default_found = dict(_discover_checkpoints([str(jepa_dir)], None, prefer_final=False))
    final_found = dict(_discover_checkpoints([str(jepa_dir)], None, prefer_final=True))
    assert all(p.name.endswith(".best.pt") for p in default_found.values())
    assert all(p.name.endswith(".resume.pt") for p in final_found.values())
    filtered = _discover_checkpoints([str(base_dir)], None, only_subdirs=["nonexistent_job"])
    assert filtered == []
