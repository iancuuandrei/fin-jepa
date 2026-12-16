"""Fault-tolerant, pausable, resumable Colab RTX PRO 6000 Blackwell trainer for NAVL-AW-JEPA.

Preemptively hardened guarantees:
- Multi-shard GPU-resident concatenation across months & assets with segment/outage isolation;
- Wall-clock chronological Purged Walk-Forward Train / Val / Test splits (zero leakage);
- Deterministic RNG-isolated OOS validation (``.best.pt`` selected by ``val_loss``);
- Atomic checkpointing (temp + fsync + os.replace) + SHA-256 sidecar receipt + exact RNG
  restoration so pause/resume produces bit-close identical weights to an uninterrupted run;
- 5-second ``--preflight`` health check before spending GPU hours;
- SIGINT / SIGTERM PauseSignalGuard + ``--max-minutes`` / ``--session-steps`` clean pause;
- Fail-fast NaN/Inf circuit breaker (never burns hours of GPU credits on diverged weights).
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from fin_jepa.data.memmap_store import GPUResidentVolLiquidityBatcher
from fin_jepa.data.synthetic import SyntheticVolLiquidityDataset
from fin_jepa.kernels.triton_ops import is_triton_available
from fin_jepa.models.encoders import SURFACE_PLANS, configure_surfaces, surface_compile_mode
from fin_jepa.models.navl_aw_jepa import MODEL_PRESETS, NAVLAWJEPA, count_parameters
from fin_jepa.native.accel import is_native_available
from fin_jepa.runtime.checkpointing import load_verified_checkpoint, save_atomic_checkpoint
from fin_jepa.runtime.resilient_io import PauseSignalGuard
from fin_jepa.surface.no_arbitrage import static_arbitrage_diagnostics


def cosine_lr(step: int, warmup_steps: int, max_steps: int, base_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(warmup_steps, 1))
    progress = min(1.0, float(step - warmup_steps) / float(max(max_steps - warmup_steps, 1)))
    return base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def scheduled_lr(
    step: int,
    warmup_steps: int,
    max_steps: int,
    base_lr: float,
    *,
    lr_schedule: str = "cosine",
    lr_hold_steps: int = 0,
) -> float:
    """LR schedule supporting cosine warmup, constant LR, or constant-hold-then-cosine."""
    if lr_schedule == "constant":
        return float(base_lr)
    if lr_schedule != "cosine":
        raise ValueError(f"Unknown lr_schedule: {lr_schedule!r}")
    if lr_hold_steps > 0:
        if step < lr_hold_steps:
            return float(base_lr)
        progress = min(1.0, float(step - lr_hold_steps) / float(max(max_steps - lr_hold_steps, 1)))
        return float(base_lr) * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))
    return cosine_lr(step, warmup_steps, max_steps, base_lr)


def parse_polar_weight_schedule(spec: str) -> list[tuple[int, float]]:
    """Parse piecewise ``'300:0.02,600:1.5,3750:0.25'`` into sorted (end_step, val) pairs."""
    stages: list[tuple[int, float]] = []
    prev_end = 0
    for token in spec.split(","):
        item = token.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Invalid schedule segment {item!r}; expected 'end_step:value'.")
        end_str, val_str = item.split(":", 1)
        end_step = int(end_str.strip())
        val = float(val_str.strip())
        if end_step <= prev_end:
            raise ValueError(f"Schedule end_steps must be strictly increasing, got {spec!r}.")
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"Schedule values must be finite and >= 0, got {val!r}.")
        stages.append((end_step, val))
        prev_end = end_step
    if not stages:
        raise ValueError("Empty polar weight schedule.")
    return stages


def resolve_step_polar_weight(
    step: int,
    schedule: list[tuple[int, float]] | None,
    default_weight: float,
) -> float:
    """Return active regularization weight for a 0-indexed training step."""
    if not schedule:
        return float(default_weight)
    for end_step, val in schedule:
        if step < end_step:
            return float(val)
    return float(schedule[-1][1])


def compute_schedule_exposure(
    *,
    max_steps: int,
    warmup_steps: int,
    base_lr: float,
    lr_schedule: str,
    lr_hold_steps: int,
    polar_schedule: list[tuple[int, float]] | None,
    default_weight: float,
) -> dict[str, Any]:
    """Audit exact cumulative nominal and LR-weighted regularization exposure across training."""
    total_lam = 0.0
    total_lr_lam = 0.0
    first_600_lam = 0.0
    first_600_lr_lam = 0.0
    stage_boundaries = [end for end, _ in (polar_schedule or []) if end < max_steps]
    for s in range(max_steps):
        lr_s = scheduled_lr(
            s,
            warmup_steps,
            max_steps,
            base_lr,
            lr_schedule=lr_schedule,
            lr_hold_steps=lr_hold_steps,
        )
        lam_s = resolve_step_polar_weight(s, polar_schedule, default_weight)
        total_lam += lam_s
        total_lr_lam += lr_s * lam_s
        if s < min(600, max_steps):
            first_600_lam += lam_s
            first_600_lr_lam += lr_s * lam_s
    return {
        "max_steps": int(max_steps),
        "stage_boundaries": stage_boundaries,
        "first_600_sum_lambda": total_lam if max_steps <= 600 else first_600_lam,
        "first_600_sum_lr_lambda": total_lr_lam if max_steps <= 600 else first_600_lr_lam,
        "total_sum_lambda": total_lam,
        "total_sum_lr_lambda": total_lr_lam,
    }


def resolve_shard_dirs(memmap_dir: str | None, memmap_dirs: list[str] | None) -> list[Path]:
    """Resolve explicit shard paths, globs, or parent folders containing manifest.json shards."""
    raw_inputs: list[str] = []
    if memmap_dir:
        raw_inputs.append(memmap_dir)
    if memmap_dirs:
        raw_inputs.extend(memmap_dirs)
    if not raw_inputs:
        return []

    found: list[Path] = []
    seen: set[Path] = set()
    for spec in raw_inputs:
        matches = glob.glob(spec) if any(ch in spec for ch in "*?[]") else [spec]
        for m in sorted(matches):
            p = Path(m)
            if (p / "manifest.json").exists():
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    found.append(rp)
            elif p.is_dir():
                for sub in sorted(p.iterdir()):
                    if sub.is_dir() and (sub / "manifest.json").exists():
                        rp = sub.resolve()
                        if rp not in seen:
                            seen.add(rp)
                            found.append(rp)
    if not found:
        raise FileNotFoundError(f"No compiled memmap shards (manifest.json) found in {raw_inputs}.")
    return found


def _build_synthetic_gpu_batcher(
    *,
    n_steps: int,
    context_steps: int,
    horizons: tuple[int, ...],
    sub_steps: int,
    mask_ratio: float,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> GPUResidentVolLiquidityBatcher:
    ds = SyntheticVolLiquidityDataset(
        num_samples=n_steps,
        context_steps=context_steps,
        horizons=horizons,
        sub_steps=sub_steps,
        seed=seed,
    )
    gen = torch.Generator().manual_seed(seed + 999)
    total_t = n_steps + context_steps + max(horizons) + 2
    surfaces = torch.stack([ds._build_surface_step(t, gen) for t in range(total_t)], dim=0)
    micro = torch.stack([ds._build_micro_step(t, gen) for t in range(total_t)], dim=0)
    obs_mask = torch.ones((total_t, ds.grid.n_k, ds.grid.n_tau), dtype=torch.float32)
    return GPUResidentVolLiquidityBatcher(
        surfaces=surfaces,
        observed_mask=obs_mask,
        micro=micro,
        spot_vol=ds.spot_vol[:total_t],
        spreads=ds.spread_series[:total_t],
        context_steps=context_steps,
        horizons=horizons,
        mask_ratio=mask_ratio,
        device=device,
        dtype=dtype,
    )


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, separators=(",", ":")) + "\n")
        fh.flush()


@torch.no_grad()
def _latent_diagnostics(
    z_ctx: torch.Tensor,
    z_tgt: torch.Tensor,
    pred_mse: float,
    persist_mse: float,
    fut_liq: torch.Tensor,
    ou_cov_h: torch.Tensor | None = None,
    ou_chol_h: torch.Tensor | None = None,
) -> dict[str, float]:
    """Compute persistence ratio, repr/innov ranks, mean energy eta_mu, stress rho, and OU eigs."""
    zc = z_ctx.detach().float()
    zt = z_tgt.detach().float()
    persist_ratio = float(pred_mse / max(persist_mse, 1e-8))

    def _shannon_rank(mat: torch.Tensor) -> float:
        mc = mat - mat.mean(dim=0, keepdim=True)
        sv = torch.linalg.svdvals(mc)
        s_sum = float(sv.sum().item())
        if s_sum <= 1e-12:
            return 0.0
        prob = (sv / s_sum).clamp_min(1e-12)
        return float(torch.exp(-(prob * torch.log(prob)).sum()).item())

    repr_eff_rank = _shannon_rank(zc)
    innov_eff_rank = _shannon_rank(zt[:, -1, :] - zc)

    # Mean-energy fraction eta_mu = ||E[z]||^2 / E[||z||^2]
    norms = zc.norm(dim=-1)
    mean_r = float(norms.mean().item())
    mean_vec_sq = float(zc.mean(dim=0).square().sum().item())
    mean_sq_norm = float(zc.square().sum(dim=-1).mean().item())
    eta_mu = mean_vec_sq / max(mean_sq_norm, 1e-12)

    # Spearman rank correlation between ||z_ctx||_2 and realized future liquidity stress
    stress = fut_liq.detach().float().abs().mean(dim=(1, 2))
    from fin_jepa.eval.benchmark import spearman_rank_corr

    stress_rho = spearman_rank_corr(norms.cpu().numpy(), stress.cpu().numpy())

    out: dict[str, float] = {
        "persist_ratio": persist_ratio,
        "repr_eff_rank": repr_eff_rank,
        "innov_eff_rank": innov_eff_rank,
        "mean_r": mean_r,
        "eta_mu": eta_mu,
        "stress_rho": stress_rho,
    }
    if ou_cov_h is not None and ou_chol_h is not None:
        eigs = torch.linalg.eigvalsh(ou_cov_h.detach().float())
        out["ou_eig_min"] = float(eigs[..., 0].mean().item())
        diag_l = torch.diagonal(ou_chol_h.detach().float(), dim1=-2, dim2=-1).clamp_min(1e-8)
        out["ou_logdet_h"] = float((2.0 * torch.log(diag_l).mean(dim=-1)).mean().item())
    return out


def _measure_latent_grad_norms(
    model: NAVLAWJEPA,
    batch: dict[str, torch.Tensor],
    *,
    use_bf16: bool,
    lam_override: float | None = None,
) -> dict[str, float]:
    """Measure exact ||dL_trans/dz_ctx||_F and unit-weight ||dL_reg/dz_ctx||_F (tiny memory)."""
    was_training = model.training
    model.eval()
    try:
        with (
            torch.no_grad(),
            torch.autocast(
                device_type=batch["context_surface"].device.type,
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ),
        ):
            z_ctx_raw = model.online_encoder(
                batch["context_surface"],
                batch["context_micro"],
                surface_mask=batch["surface_mask"],
            )
            z_tgt = model.encode_targets(batch["future_surface"], batch["future_micro"])
        z = z_ctx_raw.detach().float().clone().requires_grad_(True)
        with torch.autocast(device_type=z.device.type, enabled=False):
            har_in = model._prepare_har_context(
                batch.get("context_har"), batch_size=z.shape[0], device=z.device
            )
            z_pred_in = z
            if har_in is not None and model.har_norm is not None and model.har_ctx_proj is not None:
                z_pred_in = z + model.har_ctx_proj(model.har_norm(har_in).float())
            pred = model.predictor(z_pred_in, model.horizons)
            if model.config.transition_loss == "ou_gmm":
                trans_loss = model.ou_gmm_loss(
                    pred["expert_means"],
                    pred["expert_poles"],
                    pred["expert_weights"],
                    pred["router_gates"],
                    model.horizons,
                    z_tgt.float(),
                    expert_log_scale=None,
                )["loss"]
            elif model.config.transition_loss == "ou_fixed_cov":
                trans_loss = model.ou_gmm_loss(
                    pred["expert_means"],
                    pred["expert_poles"],
                    pred["expert_weights"],
                    pred["router_gates"],
                    model.horizons,
                    z_tgt.float(),
                    expert_log_scale=None,
                    fixed_cov_h=model.get_buffer("fixed_ou_cov_h"),
                    fixed_chol_h=model.get_buffer("fixed_ou_chol_h"),
                )["loss"]
            elif model.config.transition_loss == "aw2":
                trans_loss = model.aw2_loss(
                    z, pred["pred_mean"], pred["pred_log_std"], z_tgt.float()
                )["loss"]
            else:
                trans_loss = (pred["pred_mean"] - z_tgt.float()).square().mean()
            g_trans = torch.autograd.grad(trans_loss, z, retain_graph=False)[0]
            g_trans_norm = float(g_trans.norm().item())

            if model.reg_loss is not None:
                z_r = z_ctx_raw.detach().float().clone().requires_grad_(True)
                reg_loss = model.reg_loss(z_r)["loss"]
                g_reg = torch.autograd.grad(reg_loss, z_r, retain_graph=False)[0]
                g_reg_unit = float(g_reg.norm().item())
            else:
                g_reg_unit = 0.0
    finally:
        if was_training:
            model.train()
    lam = (
        float(lam_override)
        if lam_override is not None
        else (float(model.config.polar_weight) if model.reg_loss is not None else 0.0)
    )
    g_reg_scaled = lam * g_reg_unit
    return {
        "g_trans": g_trans_norm,
        "g_reg_unit": g_reg_unit,
        "g_reg_scaled": g_reg_scaled,
        "g_ratio": g_reg_scaled / max(g_trans_norm, 1e-12),
    }


@torch.no_grad()
def evaluate_split(
    model: NAVLAWJEPA,
    batcher: GPUResidentVolLiquidityBatcher,
    *,
    batch_size: int,
    num_batches: int,
    use_bf16: bool,
    device: torch.device,
    eval_seed: int = 202601,
) -> dict[str, float]:
    """Deterministic, RNG-isolated out-of-sample evaluation (never disturbs training RNG!)."""
    was_training = model.training
    model.eval()
    fork_devices = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(eval_seed)
        eval_gen = torch.Generator(device=device).manual_seed(eval_seed + 17)
        losses: list[float] = []
        trans_l: list[float] = []
        reg_l: list[float] = []
        surf_l: list[float] = []
        liq_l: list[float] = []
        cal_v: list[float] = []
        bfly_v: list[float] = []
        p_ratios: list[float] = []
        repr_ranks: list[float] = []
        eff_ranks: list[float] = []
        mean_rs: list[float] = []
        eta_mus: list[float] = []
        s_rhos: list[float] = []
        k_t = model.grid.k_tensor(device=device)
        tau_t = model.grid.tau_tensor(device=device)
        for _ in range(max(num_batches, 1)):
            batch = batcher.sample_batch(batch_size, generator=eval_gen)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(
                    batch["context_surface"],
                    batch["context_micro"],
                    batch["future_surface"],
                    batch["future_micro"],
                    surface_mask=batch["surface_mask"],
                    future_liquidity_targets=batch["future_liquidity_targets"],
                    context_har=batch.get("context_har"),
                )
            losses.append(float(out["loss"].item()))
            trans_l.append(float(out["transition_loss"].item()))
            reg_l.append(float(out["reg_loss"].item()))
            surf_l.append(float(out["surface_loss"].item()))
            liq_l.append(float(out["liquidity_loss"].item()))
            arb = static_arbitrage_diagnostics(out["w_fut_hat"], k_t, tau_t)
            cal_v.append(arb.calendar_violation_rate)
            bfly_v.append(arb.butterfly_violation_rate)
            diag = _latent_diagnostics(
                out["z_ctx"],
                out["z_tgt"],
                float(out["mse_metric"].item()),
                float(out["persist_mse"].item()),
                batch["future_liquidity_targets"],
            )
            p_ratios.append(diag["persist_ratio"])
            repr_ranks.append(diag["repr_eff_rank"])
            eff_ranks.append(diag["innov_eff_rank"])
            mean_rs.append(diag["mean_r"])
            eta_mus.append(diag["eta_mu"])
            s_rhos.append(diag["stress_rho"])

    if was_training:
        model.train()
    mean_surf = float(sum(surf_l) / len(surf_l))
    mean_liq = float(sum(liq_l) / len(liq_l))
    return {
        "loss": float(sum(losses) / len(losses)),
        "trans": float(sum(trans_l) / len(trans_l)),
        "reg": float(sum(reg_l) / len(reg_l)),
        "surf": mean_surf,
        "liq": mean_liq,
        "downstream": mean_surf + mean_liq,
        "cal_arb": float(max(cal_v)),
        "bfly_arb": float(max(bfly_v)),
        "persist_ratio": float(sum(p_ratios) / len(p_ratios)),
        "repr_eff_rank": float(sum(repr_ranks) / len(repr_ranks)),
        "innov_eff_rank": float(sum(eff_ranks) / len(eff_ranks)),
        "mean_r": float(sum(mean_rs) / len(mean_rs)),
        "eta_mu": float(sum(eta_mus) / len(eta_mus)),
        "stress_rho": float(sum(s_rhos) / len(s_rhos)),
    }


def _build_batchers_and_model(
    args: argparse.Namespace,
) -> tuple[
    dict[str, Any],
    torch.device,
    bool,
    Any,
    NAVLAWJEPA,
    dict[str, GPUResidentVolLiquidityBatcher],
    list[Path],
]:
    raw_cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    resident_dtype = torch.bfloat16 if use_bf16 else torch.float32

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    base_cfg = MODEL_PRESETS[args.preset]
    cfg = dataclasses.replace(
        base_cfg,
        regularizer=args.regularizer,
        transition_loss=args.transition_loss,
        modality_mode=args.modality,
        polar_weight=(
            float(args.polar_weight) if args.polar_weight is not None else base_cfg.polar_weight
        ),
        surface_head_type=str(args.surface_head),
        use_har_context=bool(args.use_har_context),
        use_surface_anchor=bool(args.use_surface_anchor),
    )
    model = NAVLAWJEPA(cfg).to(device)
    configure_surfaces(model, args.surface_plan)

    ctx_steps = int(raw_cfg["model"]["context_steps"])
    horizons = tuple(int(h) for h in raw_cfg["model"]["horizons"])
    mask_ratio = float(raw_cfg["surface"]["mask_ratio"])

    shard_dirs = resolve_shard_dirs(args.memmap_dir, args.memmap_dirs)
    if shard_dirs:
        full_batcher = GPUResidentVolLiquidityBatcher.from_memmaps(
            shard_dirs,
            context_steps=ctx_steps,
            horizons=horizons,
            mask_ratio=mask_ratio,
            device=device,
            dtype=resident_dtype,
            verify_checksums=True,
        )
    else:
        full_batcher = _build_synthetic_gpu_batcher(
            n_steps=args.synthetic_steps,
            context_steps=ctx_steps,
            horizons=horizons,
            sub_steps=int(raw_cfg["microstructure"]["sub_steps"]),
            mask_ratio=mask_ratio,
            seed=args.seed,
            device=device,
            dtype=resident_dtype,
        )

    if args.val_fraction > 0.0 or args.test_fraction > 0.0:
        splits = full_batcher.build_purged_walkforward_splits(
            val_fraction=float(args.val_fraction),
            test_fraction=float(args.test_fraction),
            purge_bars=int(args.purge_bars),
        )
    else:
        splits = {"train": full_batcher}
    return raw_cfg, device, use_bf16, cfg, model, splits, shard_dirs


def run_preflight(args: argparse.Namespace) -> dict[str, Any]:
    """5-second preflight verifying GPU/disk/shards/kernels/step before burning credits."""
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    probe = out_dir / ".preflight_write_test"
    probe.write_text("ok", encoding="utf-8")
    probe.unlink(missing_ok=True)
    disk_free_mb = round(shutil.disk_usage(out_dir).free / (1024.0**2), 1)
    if disk_free_mb < 200.0:
        raise RuntimeError(
            f"Insufficient free disk space in {out_dir}: {disk_free_mb} MB < 200 MB."
        )

    _, device, use_bf16, _, model, splits, shard_dirs = _build_batchers_and_model(args)
    train_b = splits["train"]
    test_bs = min(int(args.batch_size), max(8, train_b.valid_origins))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    probe_model: torch.nn.Module = model
    compiled_ok = False
    if device.type == "cuda" and not args.no_compile and hasattr(torch, "compile"):
        probe_model = torch.compile(model, mode=surface_compile_mode(args.surface_plan))  # type: ignore[assignment]
        compiled_ok = True
    batch = train_b.sample_batch(test_bs)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        out = probe_model(
            batch["context_surface"],
            batch["context_micro"],
            batch["future_surface"],
            batch["future_micro"],
            surface_mask=batch["surface_mask"],
            future_liquidity_targets=batch["future_liquidity_targets"],
            context_har=batch.get("context_har"),
        )
    loss_val = float(out["loss"].detach().item())
    if not math.isfinite(loss_val):
        raise RuntimeError(f"Preflight forward loss is non-finite: {loss_val}")
    out["loss"].backward()
    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
    if not math.isfinite(grad_norm):
        raise RuntimeError(f"Preflight gradient norm is non-finite: {grad_norm}")
    arb = static_arbitrage_diagnostics(
        out["w_fut_hat"],
        model.grid.k_tensor(device=device),
        model.grid.tau_tensor(device=device),
    )
    if arb.calendar_violation_rate > 0.0 or arb.butterfly_violation_rate > 0.0:
        raise RuntimeError(f"Preflight arbitrage violation detected: {arb}")

    vram_free_gb = (
        round(torch.cuda.mem_get_info()[0] / (1024.0**3), 2) if device.type == "cuda" else 0.0
    )
    report = {
        "event": "preflight_passed",
        "surface_plan": args.surface_plan,
        "regularizer": args.regularizer,
        "batch_size": test_bs,
        "surface_chunk_frames": model.online_encoder.surface_encoder.max_frames_per_chunk,
        "peak_allocated_gib": (
            round(torch.cuda.max_memory_allocated(device) / 1024**3, 2)
            if device.type == "cuda"
            else None
        ),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "vram_free_gb": vram_free_gb,
        "disk_free_mb": disk_free_mb,
        "bf16": use_bf16,
        "torch_compile_verified": compiled_ok,
        "cpp_native_active": is_native_available(),
        "triton_active": is_triton_available(),
        "shard_count": len(shard_dirs),
        "resident_vram_mb": round(train_b.resident_bytes / (1024.0**2), 2),
        "split_origins": {k: v.valid_origins for k, v in splits.items()},
        "trainable_params": count_parameters(model, trainable_only=True),
        "probe_loss": round(loss_val, 5),
        "probe_grad_norm": round(grad_norm, 4),
        "cal_arb": arb.calendar_violation_rate,
        "bfly_arb": arb.butterfly_violation_rate,
    }
    print(json.dumps(report, indent=2))
    return report


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    """Execute one pausable/resumable training session and return final status summary."""
    raw_cfg, device, use_bf16, cfg, model, splits, shard_dirs = _build_batchers_and_model(args)
    train_batcher = splits["train"]
    val_batcher = splits.get("val")
    test_batcher = splits.get("test")
    trainable_params = count_parameters(model, trainable_only=True)

    base_lr = float(raw_cfg["training"]["learning_rate"])
    weight_decay = float(raw_cfg["training"]["weight_decay"])
    warmup_steps = min(int(raw_cfg["training"]["warmup_steps"]), max(args.max_steps // 10, 1))
    grad_clip = float(raw_cfg["training"]["grad_clip"])
    lr_schedule = str(getattr(args, "lr_schedule", "cosine"))
    lr_hold_steps = int(getattr(args, "lr_hold_steps", 0))
    ema_warmup_steps = int(getattr(args, "ema_warmup_steps", 250))
    grad_calib_batches = max(int(getattr(args, "grad_calib_batches", 8)), 1)
    polar_schedule_spec: str | None = getattr(args, "polar_weight_schedule", None)
    polar_schedule_mode = str(getattr(args, "polar_schedule_mode", "raw"))
    validation_only = bool(getattr(args, "validation_only", False))

    if getattr(args, "auto_grad_ratio", None) is not None and polar_schedule_spec is not None:
        raise ValueError("Use either --auto-grad-ratio or --polar-weight-schedule, not both.")
    parsed_schedule = (
        parse_polar_weight_schedule(polar_schedule_spec) if polar_schedule_spec else None
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=base_lr,
        weight_decay=weight_decay,
        fused=device.type == "cuda",
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag_extra = ""
    if getattr(args, "target_init_norm", None) is not None:
        tag_extra += f"_zinit{str(args.target_init_norm).replace('.', 'p')}"
    if getattr(args, "auto_grad_ratio", None) is not None:
        tag_extra += f"_gratio{str(args.auto_grad_ratio).replace('.', 'p')}"
    if polar_schedule_spec is not None:
        clean_sched = (
            polar_schedule_spec.replace(":", "at")
            .replace(",", "_")
            .replace(".", "p")
            .replace(" ", "")
        )
        tag_extra += f"_psched_{polar_schedule_mode}_{clean_sched}"
    if lr_schedule != "cosine":
        tag_extra += f"_lr{lr_schedule}"
    elif lr_hold_steps > 0:
        tag_extra += f"_lrhold{lr_hold_steps}"
    if ema_warmup_steps != 250:
        tag_extra += f"_emaw{ema_warmup_steps}"
    run_tag = (
        f"{args.preset}_{args.regularizer}_{args.transition_loss}_{args.modality}"
        f"{tag_extra}_seed{args.seed}"
    )
    resume_ckpt = out_dir / f"{run_tag}.resume.pt"
    best_ckpt = out_dir / f"{run_tag}.best.pt"
    metrics_path = out_dir / f"{run_tag}.metrics.jsonl"
    calib_receipt = out_dir / f"{run_tag}.calibration.json"

    sample_gen = torch.Generator(device=device).manual_seed(args.seed + 77)
    start_step = 0
    best_loss = float("inf")
    prior_elapsed = 0.0
    init_calibration: dict[str, Any] | None = None
    resolved_schedule: list[tuple[int, float]] | None = parsed_schedule

    if args.resume and resume_ckpt.exists():
        if calib_receipt.exists():
            init_calibration = json.loads(calib_receipt.read_text(encoding="utf-8"))
            if "resolved_polar_weight" in init_calibration:
                cfg = dataclasses.replace(
                    cfg, polar_weight=float(init_calibration["resolved_polar_weight"])
                )
                model.config = cfg
            if "resolved_polar_schedule" in init_calibration:
                resolved_schedule = [
                    (int(end_s), float(val))
                    for end_s, val in init_calibration["resolved_polar_schedule"]
                ]
        meta = load_verified_checkpoint(
            resume_ckpt,
            model=model,
            optimizer=optimizer,
            expected_cfg=cfg,
            device=device,
            sample_gen=sample_gen,
        )
        start_step = int(meta["next_step"])
        best_loss = float(meta["best_loss"])
        # Legacy ou_gmm checkpoints tracked raw val_loss (which can be negative during warmup
        # scale transient). Reset to +inf so nonnegative val_surf+val_liq selects properly.
        if val_batcher is not None and best_loss < 0.0:
            best_loss = float("inf")
        prior_elapsed = float(meta["elapsed_seconds"])
        if start_step >= args.max_steps:
            summary = {
                "event": "already_complete",
                "status": "completed",
                "run_tag": run_tag,
                "step": start_step,
                "best_loss": best_loss,
                "checkpoint": str(resume_ckpt),
            }
            print(json.dumps(summary))
            return summary
    else:
        # Fresh-start calibration strictly on training batches inside an isolated RNG fork
        # so matched seeds share bit-identical weights, global RNG state, and mini-batch streams.
        needs_cal_batches = (
            getattr(args, "target_init_norm", None) is not None
            or cfg.transition_loss == "ou_fixed_cov"
            or (getattr(args, "auto_grad_ratio", None) is not None and model.reg_loss is not None)
            or (
                parsed_schedule is not None
                and polar_schedule_mode == "gratio"
                and model.reg_loss is not None
            )
        )
        if needs_cal_batches:
            fork_devices = [device.index or 0] if device.type == "cuda" else []
            with torch.random.fork_rng(devices=fork_devices):
                torch.manual_seed(args.seed + 3000)
                cal_gen = torch.Generator(device=device).manual_seed(args.seed + 555)
                cal_bs = min(int(args.batch_size), max(8, train_batcher.valid_origins))
                cal_batches = [
                    train_batcher.sample_batch(cal_bs, generator=cal_gen)
                    for _ in range(grad_calib_batches)
                ]
                if getattr(args, "target_init_norm", None) is not None:
                    z_cal = model.calibrate_last_layer_norm_batches(
                        cal_batches,
                        target_norm=float(args.target_init_norm),
                        use_bf16=use_bf16,
                    )
                    init_calibration = {**(init_calibration or {}), "latent_init": z_cal}
                if cfg.transition_loss == "ou_fixed_cov":
                    cov_cal = model.calibrate_fixed_ou_covariance(cal_batches, use_bf16=use_bf16)
                    init_calibration = {**(init_calibration or {}), "fixed_ou_cov": cov_cal}
                if model.reg_loss is not None and (
                    getattr(args, "auto_grad_ratio", None) is not None
                    or (parsed_schedule is not None and polar_schedule_mode == "gratio")
                ):
                    g_tr_vals: list[float] = []
                    g_rg_vals: list[float] = []
                    for cb in cal_batches:
                        gn = _measure_latent_grad_norms(model, cb, use_bf16=use_bf16)
                        g_tr_vals.append(gn["g_trans"])
                        g_rg_vals.append(gn["g_reg_unit"])
                    mean_gtr = float(sum(g_tr_vals) / len(g_tr_vals))
                    mean_grg = float(sum(g_rg_vals) / len(g_rg_vals))
                    scale_0 = mean_gtr / max(mean_grg, 1e-12)
                    if getattr(args, "auto_grad_ratio", None) is not None:
                        gamma = float(args.auto_grad_ratio)
                        resolved_lam = float(gamma * scale_0)
                        cfg = dataclasses.replace(cfg, polar_weight=resolved_lam)
                        model.config = cfg
                        init_calibration = {
                            **(init_calibration or {}),
                            "grad_calib_batches": grad_calib_batches,
                            "target_grad_ratio": gamma,
                            "step0_g_trans": round(mean_gtr, 6),
                            "step0_g_reg_unit": round(mean_grg, 6),
                            "resolved_polar_weight": resolved_lam,
                        }
                    elif parsed_schedule is not None:
                        resolved_schedule = [
                            (end_s, float(gamma_s * scale_0)) for end_s, gamma_s in parsed_schedule
                        ]
                        init_calibration = {
                            **(init_calibration or {}),
                            "grad_calib_batches": grad_calib_batches,
                            "polar_schedule_mode": polar_schedule_mode,
                            "target_grad_ratio_schedule": [
                                [end_s, gamma_s] for end_s, gamma_s in parsed_schedule
                            ],
                            "step0_g_trans": round(mean_gtr, 6),
                            "step0_g_reg_unit": round(mean_grg, 6),
                            "resolved_polar_schedule": [
                                [end_s, lam_s] for end_s, lam_s in resolved_schedule
                            ],
                        }
                del cal_batches
        if resolved_schedule is not None:
            exposure = compute_schedule_exposure(
                max_steps=int(args.max_steps),
                warmup_steps=warmup_steps,
                base_lr=base_lr,
                lr_schedule=lr_schedule,
                lr_hold_steps=lr_hold_steps,
                polar_schedule=resolved_schedule,
                default_weight=float(cfg.polar_weight),
            )
            init_calibration = {
                **(init_calibration or {}),
                "polar_schedule_mode": polar_schedule_mode,
                "resolved_polar_schedule": [[end_s, lam_s] for end_s, lam_s in resolved_schedule],
                "lr_schedule": lr_schedule,
                "lr_hold_steps": lr_hold_steps,
                "ema_warmup_steps": ema_warmup_steps,
                "exposure_summary": exposure,
            }
        if init_calibration is not None:
            calib_receipt.write_text(json.dumps(init_calibration, indent=2), encoding="utf-8")

    run_model: torch.nn.Module = model
    compiled_active = False
    if device.type == "cuda" and not args.no_compile and hasattr(torch, "compile"):
        try:
            run_model = torch.compile(model, mode=surface_compile_mode(args.surface_plan))  # type: ignore[assignment]
            compiled_active = True
        except Exception:
            run_model = model
            compiled_active = False

    start_banner = {
        "event": "start",
        "surface_plan": args.surface_plan,
        "run_tag": run_tag,
        "resumed_from_step": start_step,
        "target_max_steps": args.max_steps,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "bf16": use_bf16,
        "torch_compile": compiled_active,
        "triton_active": is_triton_available(),
        "cpp_native_active": is_native_available(),
        "shard_count": len(shard_dirs),
        "split_origins": {k: v.valid_origins for k, v in splits.items()},
        "best_selection_metric": "val_surf+val_liq" if val_batcher is not None else "train_loss",
        "resident_vram_mb": round(train_batcher.resident_bytes / (1024.0**2), 2),
        "trainable_params": trainable_params,
        "polar_weight": round(float(model.config.polar_weight), 8),
        "lr_schedule": lr_schedule,
        "lr_hold_steps": lr_hold_steps,
        "ema_warmup_steps": ema_warmup_steps,
        "validation_only": validation_only,
        "init_calibration": init_calibration,
    }
    print(json.dumps(start_banner))

    reg_weight_buf: torch.Tensor | None = (
        torch.tensor(float(cfg.polar_weight), device=device, dtype=torch.float32)
        if resolved_schedule is not None
        else None
    )
    boundary_steps: set[int] = set()
    if resolved_schedule is not None:
        for end_s, _ in resolved_schedule:
            if 0 < end_s < args.max_steps:
                boundary_steps.add(end_s - 1)
                boundary_steps.add(end_s)
    grad_probe_steps = {
        0,
        24,
        100,
        299,
        300,
        500,
        599,
        600,
        900,
        1000,
        1200,
        1500,
        1800,
        2000,
        2400,
        3000,
        args.max_steps - 1,
    } | boundary_steps
    effective_warmup_for_best = (
        0 if (lr_schedule == "constant" or lr_hold_steps > 0) else warmup_steps
    )

    t_session = time.monotonic()
    last_ckpt_time = t_session
    consecutive_nan = 0
    final_status = "completed"
    current_step = start_step
    last_loss = best_loss
    last_val_loss: float | None = None

    with PauseSignalGuard() as guard:
        for step in range(start_step, args.max_steps):
            current_step = step
            if guard.pause_requested:
                final_status = "paused_signal"
                break
            if args.session_steps is not None and (step - start_step) >= int(args.session_steps):
                final_status = "paused_step_budget"
                break
            if args.max_minutes is not None and (time.monotonic() - t_session) / 60.0 >= float(
                args.max_minutes
            ):
                final_status = "paused_time_budget"
                break

            lr = scheduled_lr(
                step,
                warmup_steps,
                args.max_steps,
                base_lr,
                lr_schedule=lr_schedule,
                lr_hold_steps=lr_hold_steps,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            step_lam = resolve_step_polar_weight(step, resolved_schedule, float(cfg.polar_weight))
            if reg_weight_buf is not None:
                reg_weight_buf.fill_(step_lam)

            batch = train_batcher.sample_batch(args.batch_size, generator=sample_gen)
            optimizer.zero_grad(set_to_none=True)
            try:
                with torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
                ):
                    out = run_model(
                        batch["context_surface"],
                        batch["context_micro"],
                        batch["future_surface"],
                        batch["future_micro"],
                        surface_mask=batch["surface_mask"],
                        future_liquidity_targets=batch["future_liquidity_targets"],
                        context_har=batch.get("context_har"),
                        reg_weight=reg_weight_buf,
                    )
            except Exception as exc:
                if (
                    not compiled_active
                    or step != start_step
                    or isinstance(exc, torch.OutOfMemoryError)
                ):
                    raise
                if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "reset"):
                    torch._dynamo.reset()
                run_model = model
                compiled_active = False
                print(
                    json.dumps(
                        {"event": "torch_compile_fallback", "step": step, "error": repr(exc)}
                    ),
                    flush=True,
                )
                with torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
                ):
                    out = run_model(
                        batch["context_surface"],
                        batch["context_micro"],
                        batch["future_surface"],
                        batch["future_micro"],
                        surface_mask=batch["surface_mask"],
                        future_liquidity_targets=batch["future_liquidity_targets"],
                        context_har=batch.get("context_har"),
                        reg_weight=reg_weight_buf,
                    )

            out["loss"].backward()
            grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            loss_val, grad_norm = torch.stack(
                (out["loss"].detach().float(), grad_norm_t.detach().float())
            ).tolist()
            if not (math.isfinite(loss_val) and math.isfinite(grad_norm)):
                consecutive_nan += 1
                optimizer.zero_grad(set_to_none=True)
                event_name = "nan_skipped" if not math.isfinite(loss_val) else "nan_grad_skipped"
                _append_jsonl(
                    metrics_path,
                    {"step": step, "event": event_name, "consecutive_nan": consecutive_nan},
                )
                if consecutive_nan >= args.max_consecutive_nan:
                    final_status = "aborted_nan"
                    break
                continue

            consecutive_nan = 0
            optimizer.step()
            model.update_ema(step=step, warmup_steps=ema_warmup_steps)
            last_loss = loss_val
            current_step = step + 1

            # When no val split is active, track best train_loss
            if val_batcher is None and loss_val < best_loss:
                best_loss = loss_val
                if (step - start_step) >= 1 or args.max_steps <= 10:
                    save_atomic_checkpoint(
                        best_ckpt,
                        model=model,
                        optimizer=optimizer,
                        cfg=cfg,
                        next_step=current_step,
                        best_loss=best_loss,
                        elapsed_seconds=prior_elapsed + (time.monotonic() - t_session),
                        sample_gen=sample_gen,
                        status="best",
                    )

            # Periodic RNG-isolated OOS validation & best-checkpoint selection
            eval_cadence = max(int(args.eval_every), 1)
            if val_batcher is not None and (
                current_step % eval_cadence == 0 or current_step == args.max_steps
            ):
                val_metrics = evaluate_split(
                    model,
                    val_batcher,
                    batch_size=min(args.batch_size, max(8, val_batcher.valid_origins)),
                    num_batches=int(args.eval_batches),
                    use_bf16=use_bf16,
                    device=device,
                    eval_seed=args.seed + 5000,
                )
                last_val_loss = val_metrics["loss"]
                val_select = val_metrics["downstream"]
                val_row = {
                    "event": "val_eval",
                    "step": current_step,
                    "val_loss": round(val_metrics["loss"], 5),
                    "val_trans": round(val_metrics["trans"], 5),
                    "val_reg": round(val_metrics["reg"], 5),
                    "val_surf": round(val_metrics["surf"], 5),
                    "val_liq": round(val_metrics["liq"], 5),
                    "val_downstream": round(val_select, 5),
                    "val_persist_ratio": round(val_metrics["persist_ratio"], 4),
                    "val_repr_rank": round(val_metrics["repr_eff_rank"], 2),
                    "val_eff_rank": round(val_metrics["innov_eff_rank"], 2),
                    "val_mean_r": round(val_metrics["mean_r"], 3),
                    "val_eta_mu": round(val_metrics["eta_mu"], 4),
                    "val_stress_rho": round(val_metrics["stress_rho"], 4),
                    "val_cal_arb": val_metrics["cal_arb"],
                    "val_bfly_arb": val_metrics["bfly_arb"],
                }
                _append_jsonl(metrics_path, val_row)
                print(json.dumps(val_row))
                past_warmup = (current_step >= effective_warmup_for_best) or (
                    args.max_steps <= effective_warmup_for_best
                )
                if past_warmup and math.isfinite(val_select) and val_select < best_loss:
                    best_loss = val_select
                    save_atomic_checkpoint(
                        best_ckpt,
                        model=model,
                        optimizer=optimizer,
                        cfg=cfg,
                        next_step=current_step,
                        best_loss=best_loss,
                        elapsed_seconds=prior_elapsed + (time.monotonic() - t_session),
                        sample_gen=sample_gen,
                        status="best_val",
                    )

            log_cadence = max(args.log_every, 1)
            if (
                step % log_cadence == 0
                or step == args.max_steps - 1
                or step in boundary_steps
                or step in grad_probe_steps
            ):
                arb = static_arbitrage_diagnostics(
                    out["w_fut_hat"],
                    model.grid.k_tensor(device=device),
                    model.grid.tau_tensor(device=device),
                )
                diag = _latent_diagnostics(
                    out["z_ctx"],
                    out["z_tgt"],
                    float(out["mse_metric"].item()),
                    float(out["persist_mse"].item()),
                    batch["future_liquidity_targets"],
                    ou_cov_h=out.get("ou_cov_h"),
                    ou_chol_h=out.get("ou_chol_h"),
                )
                elapsed = prior_elapsed + (time.monotonic() - t_session)
                row = {
                    "step": step,
                    "lr": round(lr, 7),
                    "active_lambda": round(step_lam, 8),
                    "loss": round(loss_val, 5),
                    "trans": round(float(out["transition_loss"].item()), 5),
                    "reg": round(float(out["reg_loss"].item()), 5),
                    "surf": round(float(out["surface_loss"].item()), 5),
                    "pred_mse": round(float(out["mse_metric"].item()), 5),
                    "persist_mse": round(float(out["persist_mse"].item()), 5),
                    "persist_ratio": round(diag["persist_ratio"], 4),
                    "repr_rank": round(diag["repr_eff_rank"], 2),
                    "eff_rank": round(diag["innov_eff_rank"], 2),
                    "mean_r": round(diag["mean_r"], 3),
                    "eta_mu": round(diag["eta_mu"], 4),
                    "stress_rho": round(diag["stress_rho"], 4),
                    "grad_norm": round(grad_norm, 4),
                    "cal_arb": arb.calendar_violation_rate,
                    "bfly_arb": arb.butterfly_violation_rate,
                    "csd_rate": round(float(out["critical_slowing_rate"].mean().item()), 5),
                    "elapsed_s": round(elapsed, 2),
                }
                if "ou_eig_min" in diag:
                    row["ou_eig_min"] = round(diag["ou_eig_min"], 6)
                    row["ou_logdet_h"] = round(diag["ou_logdet_h"], 4)
                if step in grad_probe_steps:
                    gn = _measure_latent_grad_norms(
                        model,
                        batch,
                        use_bf16=use_bf16,
                        lam_override=step_lam if model.reg_loss is not None else 0.0,
                    )
                    row["g_ratio"] = round(gn["g_ratio"], 5)
                    row["g_trans_z"] = round(gn["g_trans"], 5)
                    row["g_reg_z"] = round(gn["g_reg_scaled"], 5)
                _append_jsonl(metrics_path, row)
                print(json.dumps(row))

            now = time.monotonic()
            should_ckpt = (
                args.checkpoint_every > 0 and current_step % args.checkpoint_every == 0
            ) or (
                args.checkpoint_minutes > 0
                and (now - last_ckpt_time) / 60.0 >= float(args.checkpoint_minutes)
            )
            if should_ckpt:
                save_atomic_checkpoint(
                    resume_ckpt,
                    model=model,
                    optimizer=optimizer,
                    cfg=cfg,
                    next_step=current_step,
                    best_loss=best_loss,
                    elapsed_seconds=prior_elapsed + (now - t_session),
                    sample_gen=sample_gen,
                    status="in_progress",
                )
                last_ckpt_time = now

    total_elapsed = prior_elapsed + (time.monotonic() - t_session)
    save_atomic_checkpoint(
        resume_ckpt,
        model=model,
        optimizer=optimizer,
        cfg=cfg,
        next_step=current_step,
        best_loss=best_loss,
        elapsed_seconds=total_elapsed,
        sample_gen=sample_gen,
        status=final_status,
    )

    test_metrics: dict[str, float] | None = None
    if final_status == "completed" and test_batcher is not None and not validation_only:
        test_metrics = evaluate_split(
            model,
            test_batcher,
            batch_size=min(args.batch_size, max(8, test_batcher.valid_origins)),
            num_batches=max(int(args.eval_batches), 4),
            use_bf16=use_bf16,
            device=device,
            eval_seed=args.seed + 9000,
        )
        _append_jsonl(metrics_path, {"event": "test_eval", "step": current_step, **test_metrics})

    summary = {
        "event": "session_end",
        "status": final_status,
        "run_tag": run_tag,
        "next_step": current_step,
        "max_steps": args.max_steps,
        "validation_only": validation_only,
        "last_loss": round(last_loss, 6) if math.isfinite(last_loss) else None,
        "last_val_loss": (
            round(last_val_loss, 6)
            if last_val_loss is not None and math.isfinite(last_val_loss)
            else None
        ),
        "best_loss": round(best_loss, 6) if math.isfinite(best_loss) else None,
        "test_metrics": test_metrics,
        "elapsed_s": round(total_elapsed, 2),
        "checkpoint": str(resume_ckpt),
        "best_checkpoint": str(best_ckpt) if best_ckpt.exists() else None,
    }
    print(json.dumps(summary))
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fault-tolerant pausable NAVL-AW-JEPA trainer for Colab RTX PRO 6000"
    )
    parser.add_argument("--config", default="configs/navl_aw_jepa_8m.yaml")
    parser.add_argument("--preset", default="base_8m", choices=list(MODEL_PRESETS))
    parser.add_argument(
        "--regularizer",
        default="polar_reg",
        choices=[
            "polar_reg",
            "polar_reg_32",
            "polar_radial",
            "polar_angular",
            "polar_naive",
            "sig_reg",
            "rdm_reg",
            "none",
        ],
    )
    parser.add_argument(
        "--transition-loss",
        default="ou_gmm",
        choices=["ou_gmm", "ou_fixed_cov", "aw2", "w2", "mse"],
    )
    parser.add_argument(
        "--modality",
        default="multimodal",
        choices=["multimodal", "surface_only", "micro_only"],
    )
    parser.add_argument("--polar-weight", type=float, default=None)
    parser.add_argument(
        "--polar-weight-schedule",
        default=None,
        help="Piecewise 'end_step:val,...' schedule (e.g. '300:0.02,600:1.5,3750:0.25').",
    )
    parser.add_argument(
        "--polar-schedule-mode",
        default="raw",
        choices=["raw", "gratio"],
        help="Interpret --polar-weight-schedule values as raw lambdas or step-0 gradient ratios.",
    )
    parser.add_argument(
        "--target-init-norm",
        type=float,
        default=None,
        help="Optional step-0 calibration scaling ONLY bottleneck[-1] so E[||z||]=target.",
    )
    parser.add_argument(
        "--auto-grad-ratio",
        type=float,
        default=None,
        help="Step-0 calibration setting lambda = gamma * ||dL_trans/dz|| / ||dL_reg/dz||.",
    )
    parser.add_argument(
        "--grad-calib-batches",
        type=int,
        default=8,
        help="Training batches averaged for step-0 norm / covariance / gradient calibration.",
    )
    parser.add_argument(
        "--lr-schedule",
        default="cosine",
        choices=["cosine", "constant"],
        help="LR schedule: standard warmup+cosine or strictly constant base_lr.",
    )
    parser.add_argument(
        "--lr-hold-steps",
        type=int,
        default=0,
        help="Hold base_lr constant on [0, lr_hold_steps) with zero warmup before cosine decay.",
    )
    parser.add_argument(
        "--ema-warmup-steps",
        type=int,
        default=250,
        help="EMA decay warmup steps (set 0 for strictly constant ema_decay from step 0).",
    )
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="Exploratory mode: skip final test-split evaluation while preserving exact splits.",
    )
    parser.add_argument("--surface-head", default="ssvi", choices=["ssvi", "essvi"])
    parser.add_argument("--use-har-context", action="store_true")
    parser.add_argument("--use-surface-anchor", action="store_true")
    parser.add_argument("--memmap-dir", default=None, help="Single shard or parent shards dir.")
    parser.add_argument(
        "--memmap-dirs",
        nargs="+",
        default=None,
        help="Multiple memmap shard paths or globs concatenated into one VRAM pool.",
    )
    parser.add_argument("--val-fraction", type=float, default=0.0)
    parser.add_argument("--test-fraction", type=float, default=0.0)
    parser.add_argument("--purge-bars", type=int, default=96)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--synthetic-steps", type=int, default=2048)
    parser.add_argument("--output-dir", default="runs/navl_aw_jepa")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--resume", action="store_true", help="Resume from atomic checkpoint.")
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--checkpoint-minutes", type=float, default=5.0)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument(
        "--session-steps",
        type=int,
        default=None,
        help="Optional step budget for this session only (preserves --max-steps cosine schedule).",
    )
    parser.add_argument("--max-consecutive-nan", type=int, default=5)
    parser.add_argument("--preflight", action="store_true", help="Run 5s health check and exit.")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--surface-plan", choices=list(SURFACE_PLANS), default="reference")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.preflight:
        run_preflight(args)
    else:
        run_training(args)


if __name__ == "__main__":
    main()
