"""Fault-tolerant, pausable trainer for external DL & Ablation A3 baselines.

Trains parameter-matched baselines under the EXACT same purged walk-forward Train/Val/Test
splits, AdamW + cosine LR schedule, BF16 autocast, RNG-isolated OOS validation, and atomic
SHA-256 checkpointing contract as ``scripts/colab_train_blackwell.py``:
- ``transformer``: ~9.68M Pre-LN dense Multi-Head Self-Attention Transformer (no JEPA/WNO/SSM/SSVI)
- ``transformer_ssvi``: ~9.68M Pre-LN Transformer + Hard SSVI head (isolating WNO/SSM/JEPA)
- ``unconstrained_mlp_jepa``: ~9.76M Ablation A3 (full NAVL-AW-JEPA without Hard SSVI head)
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
from torch import nn

from fin_jepa.data.memmap_store import GPUResidentVolLiquidityBatcher
from fin_jepa.data.synthetic import SyntheticVolLiquidityDataset
from fin_jepa.kernels.triton_ops import is_triton_available
from fin_jepa.models.baselines import (
    TRANSFORMER_PRESETS,
    SupervisedSameBackboneBaseline,
    SupervisedTransformerBaseline,
    UnconstrainedMLPJEPA,
)
from fin_jepa.models.encoders import SURFACE_PLANS, configure_surfaces, surface_compile_mode
from fin_jepa.models.navl_aw_jepa import MODEL_PRESETS, count_parameters
from fin_jepa.native.accel import is_native_available
from fin_jepa.runtime.checkpointing import load_verified_checkpoint, save_atomic_checkpoint
from fin_jepa.runtime.resilient_io import PauseSignalGuard
from fin_jepa.surface.no_arbitrage import SurfaceGrid, static_arbitrage_diagnostics


def _cosine_lr(step: int, warmup_steps: int, max_steps: int, base_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(warmup_steps, 1))
    progress = min(1.0, float(step - warmup_steps) / float(max(max_steps - warmup_steps, 1)))
    return base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def _resolve_shard_dirs(memmap_dir: str | None, memmap_dirs: list[str] | None) -> list[Path]:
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


def _build_synthetic_batcher(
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


def _build_baseline_model(
    args: argparse.Namespace,
    *,
    context_steps: int,
    n_horizons: int,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any], SurfaceGrid]:
    if args.model in {"transformer", "transformer_ssvi"}:
        if args.preset not in TRANSFORMER_PRESETS:
            raise ValueError(
                f"Transformer baseline supports presets {list(TRANSFORMER_PRESETS)}, "
                f"got {args.preset!r}."
            )
        t_cfg = dataclasses.replace(
            TRANSFORMER_PRESETS[args.preset],
            context_steps=context_steps,
            n_horizons=n_horizons,
            use_hard_ssvi=(args.model == "transformer_ssvi"),
            surface_head_type=str(args.surface_head),
            use_har_context=bool(args.use_har_context),
            use_surface_anchor=bool(args.use_surface_anchor),
        )
        model: nn.Module = SupervisedTransformerBaseline(t_cfg).to(device)
        cfg_dict: dict[str, Any] = {"baseline_kind": args.model, **dataclasses.asdict(t_cfg)}
        return model, cfg_dict, model.grid

    if args.model == "supervised_same_backbone":
        base_m = MODEL_PRESETS[args.preset]
        m_cfg = dataclasses.replace(
            base_m,
            modality_mode=args.modality,
            surface_head_type=str(args.surface_head),
            use_har_context=bool(args.use_har_context),
            use_surface_anchor=bool(args.use_surface_anchor),
        )
        sup_same = SupervisedSameBackboneBaseline(m_cfg).to(device)
        cfg_dict = {"baseline_kind": "supervised_same_backbone", **dataclasses.asdict(m_cfg)}
        return sup_same, cfg_dict, sup_same.grid

    if args.model == "unconstrained_mlp_jepa":
        base_m = MODEL_PRESETS[args.preset]
        m_cfg = dataclasses.replace(
            base_m,
            regularizer=args.regularizer,
            transition_loss=args.transition_loss,
            modality_mode=args.modality,
            polar_weight=(
                float(args.polar_weight) if args.polar_weight is not None else base_m.polar_weight
            ),
            use_har_context=bool(args.use_har_context),
        )
        jepa_mlp = UnconstrainedMLPJEPA(m_cfg).to(device)
        cfg_dict = {"baseline_kind": "unconstrained_mlp_jepa", **dataclasses.asdict(m_cfg)}
        return jepa_mlp, cfg_dict, jepa_mlp.grid

    raise ValueError(f"Unsupported baseline model: {args.model!r}")


@torch.no_grad()
def _evaluate_split(
    model: nn.Module,
    batcher: GPUResidentVolLiquidityBatcher,
    *,
    grid: SurfaceGrid,
    batch_size: int,
    num_batches: int,
    use_bf16: bool,
    device: torch.device,
    eval_seed: int = 202601,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    fork_devices = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(eval_seed)
        eval_gen = torch.Generator(device=device).manual_seed(eval_seed + 17)
        losses: list[float] = []
        surf_l: list[float] = []
        liq_l: list[float] = []
        cal_v: list[float] = []
        bfly_v: list[float] = []
        k_t = grid.k_tensor(device=device)
        tau_t = grid.tau_tensor(device=device)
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
            surf_l.append(float(out["surface_loss"].item()))
            liq_l.append(float(out["liquidity_loss"].item()))
            arb = static_arbitrage_diagnostics(out["w_fut_hat"], k_t, tau_t)
            cal_v.append(arb.calendar_violation_rate)
            bfly_v.append(arb.butterfly_violation_rate)

    if was_training:
        model.train()
    mean_surf = float(sum(surf_l) / len(surf_l))
    mean_liq = float(sum(liq_l) / len(liq_l))
    return {
        "loss": float(sum(losses) / len(losses)),
        "surf": mean_surf,
        "liq": mean_liq,
        "downstream": mean_surf + mean_liq,
        "cal_arb": float(sum(cal_v) / len(cal_v)),
        "bfly_arb": float(sum(bfly_v) / len(bfly_v)),
    }


def _setup(
    args: argparse.Namespace,
) -> tuple[
    dict[str, Any],
    torch.device,
    bool,
    dict[str, Any],
    nn.Module,
    SurfaceGrid,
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

    ctx_steps = int(raw_cfg["model"]["context_steps"])
    horizons = tuple(int(h) for h in raw_cfg["model"]["horizons"])
    mask_ratio = float(raw_cfg["surface"]["mask_ratio"])

    model, cfg_dict, grid = _build_baseline_model(
        args, context_steps=ctx_steps, n_horizons=len(horizons), device=device
    )
    configure_surfaces(model, args.surface_plan)

    shard_dirs = _resolve_shard_dirs(args.memmap_dir, args.memmap_dirs)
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
        full_batcher = _build_synthetic_batcher(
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

    return raw_cfg, device, use_bf16, cfg_dict, model, grid, splits, shard_dirs


def run_preflight(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    disk_free_mb = round(shutil.disk_usage(out_dir).free / (1024.0**2), 1)
    _, device, use_bf16, _, model, grid, splits, shard_dirs = _setup(args)
    train_b = splits["train"]
    test_bs = min(int(args.batch_size), max(8, train_b.valid_origins))
    batch = train_b.sample_batch(test_bs)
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
    loss_val = float(out["loss"].detach().item())
    if not math.isfinite(loss_val):
        raise RuntimeError(f"Baseline preflight forward loss is non-finite: {loss_val}")
    out["loss"].backward()
    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
    arb = static_arbitrage_diagnostics(
        out["w_fut_hat"], grid.k_tensor(device=device), grid.tau_tensor(device=device)
    )
    report = {
        "event": "baseline_preflight_passed",
        "model": args.model,
        "preset": args.preset,
        "device": str(device),
        "bf16": use_bf16,
        "disk_free_mb": disk_free_mb,
        "cpp_native_active": is_native_available(),
        "triton_active": is_triton_available(),
        "shard_count": len(shard_dirs),
        "split_origins": {k: v.valid_origins for k, v in splits.items()},
        "trainable_params": count_parameters(model, trainable_only=True),
        "probe_loss": round(loss_val, 5),
        "probe_grad_norm": round(grad_norm, 4),
        "cal_arb": round(arb.calendar_violation_rate, 4),
        "bfly_arb": round(arb.butterfly_violation_rate, 4),
    }
    print(json.dumps(report, indent=2))
    return report


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    raw_cfg, device, use_bf16, cfg_dict, model, grid, splits, shard_dirs = _setup(args)
    train_batcher = splits["train"]
    val_batcher = splits.get("val")
    test_batcher = splits.get("test")
    trainable_params = count_parameters(model, trainable_only=True)

    base_lr = float(args.lr if args.lr is not None else raw_cfg["training"]["learning_rate"])
    weight_decay = float(raw_cfg["training"]["weight_decay"])
    warmup_steps = min(int(raw_cfg["training"]["warmup_steps"]), max(args.max_steps // 10, 1))
    grad_clip = float(raw_cfg["training"]["grad_clip"])

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=base_lr,
        weight_decay=weight_decay,
        fused=device.type == "cuda",
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.model == "unconstrained_mlp_jepa":
        run_tag = (
            f"{args.model}_{args.preset}_{args.regularizer}_{args.transition_loss}_seed{args.seed}"
        )
    else:
        run_tag = f"{args.model}_{args.preset}_seed{args.seed}"
    resume_ckpt = out_dir / f"{run_tag}.resume.pt"
    best_ckpt = out_dir / f"{run_tag}.best.pt"
    metrics_path = out_dir / f"{run_tag}.metrics.jsonl"

    sample_gen = torch.Generator(device=device).manual_seed(args.seed + 77)
    start_step = 0
    best_loss = float("inf")
    prior_elapsed = 0.0

    if args.resume and resume_ckpt.exists():
        meta = load_verified_checkpoint(
            resume_ckpt,
            model=model,
            optimizer=optimizer,
            expected_cfg=cfg_dict,
            device=device,
            sample_gen=sample_gen,
        )
        start_step = int(meta["next_step"])
        best_loss = float(meta["best_loss"])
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
                "best_checkpoint": str(best_ckpt) if best_ckpt.exists() else None,
            }
            print(json.dumps(summary))
            return summary

    run_model: nn.Module = model
    compiled_active = False
    if device.type == "cuda" and not args.no_compile and hasattr(torch, "compile"):
        try:
            run_model = torch.compile(model, mode=surface_compile_mode(args.surface_plan))  # type: ignore[assignment]
            compiled_active = True
        except Exception:
            run_model = model
            compiled_active = False

    print(
        json.dumps(
            {
                "event": "baseline_start",
                "run_tag": run_tag,
                "model": args.model,
                "resumed_from_step": start_step,
                "target_max_steps": args.max_steps,
                "device": str(device),
                "bf16": use_bf16,
                "torch_compile": compiled_active,
                "surface_plan": args.surface_plan,
                "shard_count": len(shard_dirs),
                "split_origins": {k: v.valid_origins for k, v in splits.items()},
                "trainable_params": trainable_params,
            }
        )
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

            lr = _cosine_lr(step, warmup_steps, args.max_steps, base_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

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
                    )

            out["loss"].backward()
            grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            loss_val, grad_norm = torch.stack(
                (out["loss"].detach().float(), grad_norm_t.detach().float())
            ).tolist()
            if not (math.isfinite(loss_val) and math.isfinite(grad_norm)):
                consecutive_nan += 1
                optimizer.zero_grad(set_to_none=True)
                if consecutive_nan >= args.max_consecutive_nan:
                    final_status = "aborted_nan"
                    break
                continue

            consecutive_nan = 0
            optimizer.step()
            if isinstance(model, UnconstrainedMLPJEPA):
                model.update_ema(step=step)
            last_loss = loss_val
            current_step = step + 1

            if val_batcher is None and loss_val < best_loss:
                best_loss = loss_val
                save_atomic_checkpoint(
                    best_ckpt,
                    model=model,
                    optimizer=optimizer,
                    cfg=cfg_dict,
                    next_step=current_step,
                    best_loss=best_loss,
                    elapsed_seconds=prior_elapsed + (time.monotonic() - t_session),
                    sample_gen=sample_gen,
                    status="best",
                )

            eval_cadence = max(int(args.eval_every), 1)
            if val_batcher is not None and (
                current_step % eval_cadence == 0 or current_step == args.max_steps
            ):
                val_m = _evaluate_split(
                    model,
                    val_batcher,
                    grid=grid,
                    batch_size=min(args.batch_size, max(8, val_batcher.valid_origins)),
                    num_batches=int(args.eval_batches),
                    use_bf16=use_bf16,
                    device=device,
                    eval_seed=args.seed + 5000,
                )
                last_val_loss = val_m["loss"]
                val_select = val_m["downstream"]
                val_row = {
                    "event": "val_eval",
                    "step": current_step,
                    "val_loss": round(val_m["loss"], 5),
                    "val_surf": round(val_m["surf"], 5),
                    "val_liq": round(val_m["liq"], 5),
                    "val_downstream": round(val_select, 5),
                    "val_cal_arb": round(val_m["cal_arb"], 4),
                    "val_bfly_arb": round(val_m["bfly_arb"], 4),
                }
                _append_jsonl(metrics_path, val_row)
                print(json.dumps(val_row))
                past_warmup = (current_step >= warmup_steps) or (args.max_steps <= warmup_steps)
                if past_warmup and math.isfinite(val_select) and val_select < best_loss:
                    best_loss = val_select
                    save_atomic_checkpoint(
                        best_ckpt,
                        model=model,
                        optimizer=optimizer,
                        cfg=cfg_dict,
                        next_step=current_step,
                        best_loss=best_loss,
                        elapsed_seconds=prior_elapsed + (time.monotonic() - t_session),
                        sample_gen=sample_gen,
                        status="best_val",
                    )

            log_cadence = max(args.log_every, 1)
            if step % log_cadence == 0 or step == args.max_steps - 1:
                arb = static_arbitrage_diagnostics(
                    out["w_fut_hat"], grid.k_tensor(device=device), grid.tau_tensor(device=device)
                )
                row = {
                    "step": step,
                    "lr": round(lr, 7),
                    "loss": round(loss_val, 5),
                    "surf": round(float(out["surface_loss"].item()), 5),
                    "liq": round(float(out["liquidity_loss"].item()), 5),
                    "grad_norm": round(grad_norm, 4),
                    "cal_arb": round(arb.calendar_violation_rate, 4),
                    "bfly_arb": round(arb.butterfly_violation_rate, 4),
                    "elapsed_s": round(prior_elapsed + (time.monotonic() - t_session), 2),
                }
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
                    cfg=cfg_dict,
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
        cfg=cfg_dict,
        next_step=current_step,
        best_loss=best_loss,
        elapsed_seconds=total_elapsed,
        sample_gen=sample_gen,
        status=final_status,
    )

    test_m: dict[str, float] | None = None
    if (
        final_status == "completed"
        and test_batcher is not None
        and not getattr(args, "validation_only", False)
    ):
        test_m = _evaluate_split(
            model,
            test_batcher,
            grid=grid,
            batch_size=min(args.batch_size, max(8, test_batcher.valid_origins)),
            num_batches=max(int(args.eval_batches), 4),
            use_bf16=use_bf16,
            device=device,
            eval_seed=args.seed + 9000,
        )
        _append_jsonl(metrics_path, {"event": "test_eval", "step": current_step, **test_m})

    summary = {
        "event": "baseline_session_end",
        "status": final_status,
        "run_tag": run_tag,
        "model": args.model,
        "next_step": current_step,
        "max_steps": args.max_steps,
        "last_loss": round(last_loss, 6) if math.isfinite(last_loss) else None,
        "last_val_loss": (
            round(last_val_loss, 6)
            if last_val_loss is not None and math.isfinite(last_val_loss)
            else None
        ),
        "best_loss": round(best_loss, 6) if math.isfinite(best_loss) else None,
        "test_metrics": test_m,
        "elapsed_s": round(total_elapsed, 2),
        "checkpoint": str(resume_ckpt),
        "best_checkpoint": str(best_ckpt) if best_ckpt.exists() else None,
    }
    print(json.dumps(summary))
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fault-tolerant pausable trainer for NAVL-AW-JEPA external & A3 baselines"
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=[
            "transformer",
            "transformer_ssvi",
            "unconstrained_mlp_jepa",
            "supervised_same_backbone",
        ],
    )
    parser.add_argument("--config", default="configs/navl_aw_jepa_8m.yaml")
    parser.add_argument("--preset", default="base_8m", choices=list(MODEL_PRESETS))
    parser.add_argument(
        "--regularizer",
        default="polar_reg",
        choices=["polar_reg", "polar_naive", "sig_reg", "rdm_reg", "none"],
    )
    parser.add_argument(
        "--transition-loss",
        default="ou_gmm",
        choices=["ou_gmm", "aw2", "w2", "mse"],
    )
    parser.add_argument(
        "--modality",
        default="multimodal",
        choices=["multimodal", "surface_only", "micro_only"],
    )
    parser.add_argument("--polar-weight", type=float, default=None)
    parser.add_argument("--surface-head", default="ssvi", choices=["ssvi", "essvi"])
    parser.add_argument("--use-har-context", action="store_true")
    parser.add_argument("--use-surface-anchor", action="store_true")
    parser.add_argument("--memmap-dir", default=None)
    parser.add_argument("--memmap-dirs", nargs="+", default=None)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--purge-bars", type=int, default=96)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--synthetic-steps", type=int, default=2048)
    parser.add_argument("--output-dir", default="runs/baselines")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--checkpoint-minutes", type=float, default=5.0)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--session-steps", type=int, default=None)
    parser.add_argument("--max-consecutive-nan", type=int, default=5)
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--preflight", action="store_true")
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
