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
import evaluate_benchmark as eb  # noqa: E402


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


def test_polar_reg_32_and_ou_fixed_cov_state_dict_compat() -> None:
    torch.manual_seed(17)
    cfg_ou = dataclasses.replace(
        MODEL_PRESETS["tiny"], regularizer="polar_reg", transition_loss="ou_gmm"
    )
    m_ou = NAVLAWJEPA(cfg_ou)
    assert "fixed_ou_cov_h" not in m_ou.state_dict()
    assert "fixed_ou_chol_h" not in m_ou.state_dict()

    torch.manual_seed(17)
    cfg_fixed = dataclasses.replace(
        MODEL_PRESETS["tiny"], regularizer="polar_reg_32", transition_loss="ou_fixed_cov"
    )
    m_fixed = NAVLAWJEPA(cfg_fixed)
    assert m_fixed.reg_loss is not None
    assert getattr(m_fixed.reg_loss, "radial_weight", None) == 3.0
    assert getattr(m_fixed.reg_loss, "angular_weight", None) == 2.0
    assert "fixed_ou_cov_h" in m_fixed.state_dict()
    assert "fixed_ou_chol_h" in m_fixed.state_dict()

    # Exact bit-identical initial weights shared between ou_gmm and ou_fixed_cov at same seed
    for k, v in m_ou.state_dict().items():
        assert torch.equal(v, m_fixed.state_dict()[k]), f"Init mismatch on {k}"

    batcher = _make_synth_batcher(n_steps=160)
    gen = torch.Generator().manual_seed(42)
    cal_batches = [batcher.sample_batch(8, generator=gen) for _ in range(8)]
    cov_stats = m_fixed.calibrate_fixed_ou_covariance(cal_batches)
    assert cov_stats["num_batches"] == 8
    assert cov_stats["eig_min"] > 0.0
    cov_before = m_fixed.get_buffer("fixed_ou_cov_h").clone()

    b = cal_batches[0]
    out = m_fixed(
        b["context_surface"],
        b["context_micro"],
        b["future_surface"],
        b["future_micro"],
        surface_mask=b["surface_mask"],
        future_liquidity_targets=b["future_liquidity_targets"],
    )
    assert torch.isfinite(out["loss"])
    assert torch.allclose(out["ou_cov_h"][0, 0], cov_before, atol=1e-6)
    out["loss"].backward()
    assert torch.equal(m_fixed.get_buffer("fixed_ou_cov_h"), cov_before)


def test_equal_exposure_order_schedule_neutralizes_warmup_bias() -> None:
    lo_hi = tr.parse_polar_weight_schedule("300:0.02,600:1.50,3750:0.25")
    hi_lo = tr.parse_polar_weight_schedule("300:1.50,600:0.02,3750:0.25")

    # Under standard 375-step linear warmup, LR-weighted exposure in first 600 steps diverges (>2x)
    exp_warm_lh = tr.compute_schedule_exposure(
        max_steps=3750,
        warmup_steps=375,
        base_lr=3e-4,
        lr_schedule="cosine",
        lr_hold_steps=0,
        polar_schedule=lo_hi,
        default_weight=0.05,
    )
    exp_warm_hl = tr.compute_schedule_exposure(
        max_steps=3750,
        warmup_steps=375,
        base_lr=3e-4,
        lr_schedule="cosine",
        lr_hold_steps=0,
        polar_schedule=hi_lo,
        default_weight=0.05,
    )
    assert exp_warm_lh["first_600_sum_lr_lambda"] / exp_warm_hl["first_600_sum_lr_lambda"] > 2.0

    # With lr_hold_steps=600, both nominal AND LR-weighted exposures match to machine precision
    exp_hold_lh = tr.compute_schedule_exposure(
        max_steps=3750,
        warmup_steps=375,
        base_lr=3e-4,
        lr_schedule="cosine",
        lr_hold_steps=600,
        polar_schedule=lo_hi,
        default_weight=0.05,
    )
    exp_hold_hl = tr.compute_schedule_exposure(
        max_steps=3750,
        warmup_steps=375,
        base_lr=3e-4,
        lr_schedule="cosine",
        lr_hold_steps=600,
        polar_schedule=hi_lo,
        default_weight=0.05,
    )
    for key in (
        "first_600_sum_lambda",
        "first_600_sum_lr_lambda",
        "total_sum_lambda",
        "total_sum_lr_lambda",
    ):
        assert exp_hold_lh[key] == pytest.approx(exp_hold_hl[key], rel=1e-12)


def test_order_schedule_resume_validation_only_and_fixed_cov_benchmark(tmp_path: Path) -> None:
    def _cli(out_dir: Path, sched: str, session_steps: int | None = None) -> list[str]:
        args = [
            "--config",
            str(ROOT / "configs" / "navl_aw_jepa_8m.yaml"),
            "--preset",
            "tiny",
            "--regularizer",
            "polar_reg_32",
            "--transition-loss",
            "ou_fixed_cov",
            "--surface-head",
            "essvi",
            "--use-har-context",
            "--use-surface-anchor",
            "--polar-weight-schedule",
            sched,
            "--polar-schedule-mode",
            "gratio",
            "--grad-calib-batches",
            "8",
            "--lr-schedule",
            "cosine",
            "--lr-hold-steps",
            "4",
            "--ema-warmup-steps",
            "0",
            "--validation-only",
            "--synthetic-steps",
            "480",
            "--val-fraction",
            "0.20",
            "--test-fraction",
            "0.15",
            "--purge-bars",
            "10",
            "--batch-size",
            "8",
            "--max-steps",
            "6",
            "--log-every",
            "1",
            "--eval-every",
            "3",
            "--checkpoint-every",
            "2",
            "--output-dir",
            str(out_dir),
            "--seed",
            "13",
            "--cpu",
            "--no-compile",
            "--resume",
        ]
        if session_steps is not None:
            args += ["--session-steps", str(session_steps)]
        return args

    lh_dir = tmp_path / "low_high"
    hl_dir = tmp_path / "high_low"
    # Pause low_high mid-schedule and resume cleanly
    s_lh1 = tr.run_training(tr.build_parser().parse_args(_cli(lh_dir, "2:0.02,4:1.50,6:0.25", 3)))
    assert s_lh1["status"] == "paused_step_budget" and s_lh1["next_step"] == 3
    s_lh2 = tr.run_training(tr.build_parser().parse_args(_cli(lh_dir, "2:0.02,4:1.50,6:0.25")))
    assert s_lh2["status"] == "completed" and s_lh2["validation_only"] is True
    assert s_lh2["test_metrics"] is None

    s_hl = tr.run_training(tr.build_parser().parse_args(_cli(hl_dir, "2:1.50,4:0.02,6:0.25")))
    assert s_hl["status"] == "completed" and s_hl["test_metrics"] is None

    cal_lh = json.loads(next(lh_dir.glob("*.calibration.json")).read_text(encoding="utf-8"))
    cal_hl = json.loads(next(hl_dir.glob("*.calibration.json")).read_text(encoding="utf-8"))
    assert cal_lh["grad_calib_batches"] == 8
    assert cal_lh["step0_g_trans"] == cal_hl["step0_g_trans"]
    assert cal_lh["step0_g_reg_unit"] == cal_hl["step0_g_reg_unit"]
    assert cal_lh["exposure_summary"]["total_sum_lr_lambda"] == pytest.approx(
        cal_hl["exposure_summary"]["total_sum_lr_lambda"], rel=1e-12
    )
    # Verify no test_eval event was emitted in validation-only mode and active_lambda stepped
    rows_lh = [
        json.loads(ln)
        for ln in next(lh_dir.glob("*.metrics.jsonl")).read_text("utf-8").splitlines()
    ]
    assert any(r.get("event") == "val_eval" for r in rows_lh)
    assert not any(r.get("event") == "test_eval" for r in rows_lh)
    step_lams = {r["step"]: r["active_lambda"] for r in rows_lh if "active_lambda" in r}
    assert step_lams[0] < step_lams[2] and step_lams[2] > step_lams[4]

    # Evaluate ou_fixed_cov checkpoints strictly on validation split (--eval-split val)
    bench_out = tmp_path / "bench_val"
    payload = eb.run_benchmark(
        eb.build_parser().parse_args(
            [
                "--config",
                str(ROOT / "configs" / "navl_aw_jepa_8m.yaml"),
                "--checkpoints-dir",
                str(tmp_path),
                "--only-subdirs",
                "low_high",
                "high_low",
                "--eval-split",
                "val",
                "--synthetic-steps",
                "480",
                "--val-fraction",
                "0.20",
                "--test-fraction",
                "0.15",
                "--purge-bars",
                "10",
                "--batch-size",
                "8",
                "--max-eval-windows",
                "16",
                "--max-hedge-paths",
                "4",
                "--hedge-episode-len",
                "4",
                "--hedge-step-stride",
                "2",
                "--bootstrap-reps",
                "100",
                "--prefer-final",
                "--skip-classical-baselines",
                "--output-dir",
                str(bench_out),
                "--cpu",
            ]
        )
    )
    assert payload["eval_split"] == "val"
    assert len(payload["models"]) == 2
    assert "Evaluation split:** `val`" in (bench_out / "paper_tables.md").read_text("utf-8")


def test_stability_queue_and_notebooks_valid() -> None:
    q = yaml.safe_load((ROOT / "configs" / "v3_stability_crypto_8m.yaml").read_text("utf-8"))
    assert len(q["jobs"]) == 12
    by_id = {j["id"]: j for j in q["jobs"]}
    assert by_id["v3_stab_polar32_lam005_seed13"]["regularizer"] == "polar_reg_32"
    assert by_id["v3_stab_polar32_gratio005_seed13"]["grad_calib_batches"] == 8
    assert by_id["v3_stab_polar32_low_high_seed13"]["lr_hold_steps"] == 600
    assert by_id["v3_stab_polar32_low_high_seed13"]["ema_warmup_steps"] == 0
    assert by_id["v3_stab_polar32_high_low_seed13"]["lr_hold_steps"] == 600
    assert by_id["v3_stab_noreg_mse_seed13"]["transition_loss"] == "mse"
    assert by_id["v3_stab_noreg_ou_fixed_cov_seed13"]["transition_loss"] == "ou_fixed_cov"
    assert by_id["v3_stab_polar005_zinit8_seed13"]["target_init_norm"] == 8.0

    q_ms = yaml.safe_load(
        (ROOT / "configs" / "v3_stability_crypto_multiseed_8m.yaml").read_text("utf-8")
    )
    assert len(q_ms["jobs"]) == 17
    assert {j["seed"] for j in q_ms["jobs"]} == {13, 29, 47}
    assert any(j["id"] == "v3_stab_sigreg_gratio030_seed13" for j in q_ms["jobs"])

    for nb_name in (
        "04_equity_liquidity_from_archive.ipynb",
        "05_crypto_stability_intervention.ipynb",
    ):
        nb = json.loads((ROOT / "notebooks" / nb_name).read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4 and len(nb["cells"]) >= 2
