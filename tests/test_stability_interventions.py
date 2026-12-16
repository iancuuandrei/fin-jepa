"""Tests for last-layer latent norm calibration, gradient-ratio calibration, and probe metrics."""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import pytest
import torch
import yaml

from fin_jepa.data.memmap_store import GPUResidentVolLiquidityBatcher
from fin_jepa.data.synthetic import SyntheticVolLiquidityDataset
from fin_jepa.eval.benchmark import evaluate_model_on_batcher, format_benchmark_markdown
from fin_jepa.models.navl_aw_jepa import MODEL_PRESETS, NAVLAWJEPA

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import colab_train_blackwell as tr  # noqa: E402


def _make_synth_batcher(n_steps: int = 320, seed: int = 11) -> GPUResidentVolLiquidityBatcher:
    ds = SyntheticVolLiquidityDataset(
        num_samples=n_steps, context_steps=4, horizons=(1, 4, 15, 60), sub_steps=32, seed=seed
    )
    gen = torch.Generator().manual_seed(seed + 1)
    total_t = n_steps + 4 + 60 + 2
    surfaces = torch.stack([ds._build_surface_step(t, gen) for t in range(total_t)], dim=0)
    micro = torch.stack([ds._build_micro_step(t, gen) for t in range(total_t)], dim=0)
    mask = torch.ones((total_t, ds.grid.n_k, ds.grid.n_tau), dtype=torch.float32)
    return GPUResidentVolLiquidityBatcher(
        surfaces=surfaces,
        observed_mask=mask,
        micro=micro,
        spot_vol=ds.spot_vol[:total_t],
        spreads=ds.spread_series[:total_t],
        context_steps=4,
        horizons=(1, 4, 15, 60),
        mask_ratio=0.15,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )


def test_calibrate_last_layer_norm_preserves_upstream_weights_and_syncs_ema() -> None:
    torch.manual_seed(7)
    cfg = dataclasses.replace(
        MODEL_PRESETS["tiny"],
        regularizer="polar_reg",
        transition_loss="ou_gmm",
        surface_head_type="essvi",
        use_har_context=True,
        use_surface_anchor=True,
    )
    model = NAVLAWJEPA(cfg)
    batcher = _make_synth_batcher(n_steps=160)
    batch = batcher.sample_batch(8)

    upstream_before = {
        k: v.clone()
        for k, v in model.online_encoder.state_dict().items()
        if not k.startswith("bottleneck.2.")
    }
    model.online_encoder.eval()
    with torch.no_grad():
        z_before = model.online_encoder(
            batch["context_surface"], batch["context_micro"], surface_mask=batch["surface_mask"]
        )
    model.online_encoder.train()

    stats = model.calibrate_last_layer_norm(
        batch["context_surface"],
        batch["context_micro"],
        target_norm=8.0,
        surface_mask=batch["surface_mask"],
    )
    assert stats["post_norm"] == pytest.approx(8.0, rel=1e-4)
    assert stats["scale_factor"] == pytest.approx(8.0 / stats["pre_norm"], rel=1e-4)

    # Every upstream parameter must remain bit-identical
    for k, v_old in upstream_before.items():
        assert torch.equal(model.online_encoder.state_dict()[k], v_old), f"Modified {k}"

    # EMA target encoder must match online encoder exactly after calibration
    assert model.target_encoder is not None
    for k, v_on in model.online_encoder.state_dict().items():
        assert torch.equal(model.target_encoder.state_dict()[k], v_on)

    # Directions must be preserved identically (pure positive scaling of z)
    model.online_encoder.eval()
    with torch.no_grad():
        z_after = model.online_encoder(
            batch["context_surface"], batch["context_micro"], surface_mask=batch["surface_mask"]
        )
    cos = torch.nn.functional.cosine_similarity(z_before, z_after, dim=-1)
    assert torch.allclose(cos, torch.ones_like(cos), atol=1e-5)


@pytest.mark.parametrize("reg", ["polar_radial", "polar_angular"])
def test_polar_radial_and_angular_regularizers_step(reg: str) -> None:
    torch.manual_seed(3)
    cfg = dataclasses.replace(MODEL_PRESETS["tiny"], regularizer=reg, transition_loss="ou_gmm")
    model = NAVLAWJEPA(cfg)
    batcher = _make_synth_batcher(n_steps=160)
    batch = batcher.sample_batch(8)
    out = model(
        batch["context_surface"],
        batch["context_micro"],
        batch["future_surface"],
        batch["future_micro"],
        surface_mask=batch["surface_mask"],
        future_liquidity_targets=batch["future_liquidity_targets"],
    )
    assert torch.isfinite(out["loss"])
    assert "ou_cov_h" in out and "ou_chol_h" in out
    out["loss"].backward()
    assert model.online_encoder.bottleneck[-1].weight.grad is not None


def test_trainer_calibration_resume_and_diagnostics(tmp_path: Path) -> None:
    out_dir = tmp_path / "run_cal"
    base_cli = [
        "--config",
        str(ROOT / "configs" / "navl_aw_jepa_8m.yaml"),
        "--preset",
        "tiny",
        "--regularizer",
        "polar_reg",
        "--transition-loss",
        "ou_gmm",
        "--surface-head",
        "essvi",
        "--use-har-context",
        "--use-surface-anchor",
        "--target-init-norm",
        "8.0",
        "--auto-grad-ratio",
        "0.30",
        "--synthetic-steps",
        "260",
        "--val-fraction",
        "0.15",
        "--test-fraction",
        "0.10",
        "--purge-bars",
        "10",
        "--batch-size",
        "8",
        "--max-steps",
        "4",
        "--session-steps",
        "2",
        "--log-every",
        "1",
        "--eval-every",
        "2",
        "--checkpoint-every",
        "2",
        "--output-dir",
        str(out_dir),
        "--cpu",
        "--no-compile",
        "--resume",
    ]
    s1 = tr.run_training(tr.build_parser().parse_args(base_cli))
    assert s1["status"] == "paused_step_budget" and s1["next_step"] == 2
    cal_files = list(out_dir.glob("*.calibration.json"))
    assert len(cal_files) == 1
    cal = json.loads(cal_files[0].read_text(encoding="utf-8"))
    assert cal["latent_init"]["post_norm"] == pytest.approx(8.0, rel=1e-3)
    assert cal["resolved_polar_weight"] > 0.0

    # Resume must honor calibration sidecar and complete cleanly
    s2 = tr.run_training(tr.build_parser().parse_args(base_cli))
    assert s2["status"] == "completed" and s2["next_step"] == 4

    metrics_files = list(out_dir.glob("*.metrics.jsonl"))
    rows = [json.loads(line) for line in metrics_files[0].read_text(encoding="utf-8").splitlines()]
    step0 = next(r for r in rows if r.get("step") == 0 and "repr_rank" in r)
    assert all(
        k in step0 for k in ("repr_rank", "eff_rank", "mean_r", "eta_mu", "ou_eig_min", "g_ratio")
    )
    assert step0["mean_r"] == pytest.approx(8.0, rel=0.15)


def test_benchmark_reports_repr_geometry_and_frozen_z_probe() -> None:
    torch.manual_seed(5)
    cfg = dataclasses.replace(
        MODEL_PRESETS["tiny"],
        regularizer="polar_reg",
        transition_loss="ou_gmm",
        surface_head_type="essvi",
        use_har_context=True,
        use_surface_anchor=True,
    )
    model = NAVLAWJEPA(cfg)
    batcher = _make_synth_batcher(n_steps=260)
    splits = batcher.build_purged_walkforward_splits(
        val_fraction=0.15, test_fraction=0.15, purge_bars=10
    )
    bundle = evaluate_model_on_batcher(
        model,
        splits["test"],
        name="tiny_probe_check",
        batch_size=16,
        max_eval_windows=32,
        max_hedge_paths=8,
        hedge_episode_len=4,
        hedge_step_stride=2,
        train_batcher=splits["train"],
    )
    m = bundle.metrics
    assert m.repr_rank is not None and m.repr_rank > 1.0
    assert m.mean_r is not None and m.mean_r > 0.0
    assert m.eta_mu is not None and 0.0 <= m.eta_mu <= 1.0
    assert m.z_probe_rv_r2 is not None and m.z_probe_spread_r2 is not None
    assert m.z_probe_tail_auroc is not None and 0.0 <= m.z_probe_tail_auroc <= 1.0
    md = format_benchmark_markdown([bundle])
    assert "Table 2b: Latent Representation Geometry & Frozen-z Linear Probe" in md


def test_stability_queue_and_notebooks_valid() -> None:
    q_text = (ROOT / "configs" / "v3_stability_crypto_8m.yaml").read_text(encoding="utf-8")
    q = yaml.safe_load(q_text)
    assert len(q["jobs"]) == 5
    assert q["jobs"][0]["target_init_norm"] == 8.0
    assert q["jobs"][2]["auto_grad_ratio"] == 0.30
    assert q["jobs"][3]["auto_grad_ratio"] == 0.05
    for nb_name in (
        "04_equity_liquidity_from_archive.ipynb",
        "05_crypto_stability_intervention.ipynb",
    ):
        nb = json.loads((ROOT / "notebooks" / nb_name).read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4 and len(nb["cells"]) >= 2
