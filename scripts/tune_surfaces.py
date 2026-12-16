"""Time disposable full training steps on local shards before starting a sweep."""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from fin_jepa.models.encoders import SURFACE_PLANS, configure_surfaces, surface_compile_mode
from fin_jepa.runtime.resilient_io import atomic_write_json

if __package__:
    from . import colab_train_blackwell as trainer
else:
    import colab_train_blackwell as trainer


def select_plan(rows: list[dict[str, Any]], budget: int) -> str:
    eligible = [
        row
        for row in rows
        if row.get("status") == "ok"
        and row["peak_bytes"] <= budget
        and math.isfinite(row["seconds"])
        and row["seconds"] > 0
    ]
    if not eligible:
        raise RuntimeError("No stable surface plan within the memory budget. Stop before training.")
    fastest = min(eligible, key=lambda row: row["seconds"])
    # Avoid paying autotune compile time on every job unless it clears 5% speedup.
    if fastest["plan"] == "full_dft_autotune":
        for row in eligible:
            if row["plan"] == "full_dft" and fastest["seconds"] >= 0.95 * row["seconds"]:
                fastest = row
                break
    # Avoid switching arithmetic for timing noise alone.
    for row in eligible:
        if row["plan"] == "reference" and fastest["seconds"] >= 0.97 * row["seconds"]:
            return "reference"
    return str(fastest["plan"])


def tune(args: argparse.Namespace) -> dict[str, Any]:
    if args.surface_plan != "reference":
        raise ValueError("Tuning requires the reference model as the control.")
    raw, device, bf16, _, base, splits, shards = trainer._build_batchers_and_model(args)
    cuda = device.type == "cuda"
    batcher = splits["train"]
    total = torch.cuda.get_device_properties(device).total_memory if cuda else 0
    if cuda:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.cuda.empty_cache()
        available = torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_allocated(device)
        total = min(available, total)
    high_vram = cuda and total >= 72 * 1024**3
    budget = int((0.88 if high_vram else 0.85) * total)
    candidate_plans: tuple[str, ...] = (
        ("reference", "dft_4096", "full_fft", "full_fft_nhwc", "full_dft", "full_dft_autotune")
        if high_vram
        else tuple(p for p in SURFACE_PLANS if cuda or p != "full_dft_autotune")
    )
    probe = batcher.sample_batch(min(8, args.batch_size))

    @torch.no_grad()
    def features(model: torch.nn.Module) -> torch.Tensor:
        enc = model.online_encoder.surface_encoder
        enc.eval()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            return enc(probe["context_surface"], probe["surface_mask"]).float()

    control = features(base)
    training = raw["training"]

    def measure(name: str) -> dict[str, Any]:
        torch.manual_seed(args.seed)
        sample_gen = torch.Generator(device=device).manual_seed(args.seed + 77)
        model = copy.deepcopy(base)
        configure_surfaces(model, name)
        rel = float(((features(model) - control).norm() / control.norm().clamp_min(1e-8)).item())
        tolerance = 0.02 if bf16 else (0.003 if cuda else 1e-5)
        if not math.isfinite(rel):
            return {"plan": name, "status": "nonfinite_features"}
        if rel > tolerance:
            return {"plan": name, "status": "feature_mismatch", "relative_error": rel}
        model.train()
        compile_mode = surface_compile_mode(name)
        run = (
            torch.compile(model, mode=compile_mode)
            if cuda and not args.no_compile and hasattr(torch, "compile")
            else model
        )
        optim = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=float(training["learning_rate"]),
            weight_decay=float(training["weight_decay"]),
            fused=cuda,
        )
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        warmup = 2 if cuda else 1
        times = []
        for i in range(warmup + args.timed_steps):
            start = time.perf_counter()
            optim.param_groups[0]["lr"] = trainer.cosine_lr(
                i,
                min(int(training["warmup_steps"]), max(args.max_steps // 10, 1)),
                args.max_steps,
                float(training["learning_rate"]),
            )
            batch = batcher.sample_batch(args.batch_size, generator=sample_gen)
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                out = run(**batch)
            out["loss"].backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(training["grad_clip"]))
            loss_val, norm_val = torch.stack(
                (out["loss"].detach().float(), norm.detach().float())
            ).tolist()
            if not math.isfinite(loss_val):
                return {"plan": name, "status": "nonfinite_loss"}
            if not math.isfinite(norm_val):
                return {"plan": name, "status": "nonfinite_gradients"}
            optim.step()
            model.update_ema(step=i)
            if cuda:
                torch.cuda.synchronize(device)
            if i >= warmup:  # Exclude compilation, cuDNN benchmark and kernel warmup.
                times.append(time.perf_counter() - start)
        peak = torch.cuda.max_memory_allocated(device) if cuda else 0
        return {
            "plan": name,
            "status": "ok" if peak <= budget else "low_headroom",
            "seconds": statistics.median(times),
            "samples_s": times,
            "peak_bytes": peak,
            "peak_gib": round(peak / 1024**3, 2),
            "relative_error": rel,
        }

    rows = []
    for name in candidate_plans:
        print(json.dumps({"event": "timing", "plan": name}), flush=True)
        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "reset"):
            torch._dynamo.reset()
        try:
            row = measure(name)
        except torch.OutOfMemoryError:
            row = {"plan": name, "status": "oom"}
        except RuntimeError as exc:
            row = {"plan": name, "status": "error", "error": repr(exc)}
        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "reset"):
            torch._dynamo.reset()
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
        rows.append(row)
        print(json.dumps(row), flush=True)
    winner = select_plan(rows, budget)
    seconds = next(row["seconds"] for row in rows if row["plan"] == winner)
    reference = next((row.get("seconds") for row in rows if row["plan"] == "reference"), None)
    return {
        "event": "surface_plan_selected",
        "surface_plan": winner,
        "median_step_s": round(seconds, 4),
        "speedup_vs_reference": round(reference / seconds, 3) if reference else None,
        "projected_train_hours_excl_eval_io": round(args.max_steps * seconds / 3600, 2),
        "batch_size": args.batch_size,
        "windows_per_second": round(args.batch_size / seconds, 1),
        "device": torch.cuda.get_device_name(device) if cuda else "cpu",
        "shard_count": len(shards),
        "budget_bytes": budget,
        "measurements": rows,
    }


def main() -> None:
    parser = trainer.build_parser()
    parser.add_argument("--timed-steps", type=int, default=5)
    args = parser.parse_args()
    if not args.cpu and not torch.cuda.is_available():
        parser.error("Connect a GPU for Colab tuning.")
    if args.timed_steps < 1:
        parser.error("At least one timed step is required.")
    report = tune(args)
    root = Path(args.output_dir)
    root.mkdir(exist_ok=True, parents=True)
    atomic_write_json(root / "surface_timing.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "measurements"}), flush=True)


if __name__ == "__main__":
    main()
