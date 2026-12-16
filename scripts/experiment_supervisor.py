"""Pausable, resumable multi-run experiment supervisor for Colab GPU sweeps + auto-benchmark.

Reads a declarative YAML queue of runs (NAVL-AW-JEPA primary, A1-A5 ablations, and external
DL / A3 baselines), persists atomic progress to ``supervisor_state.json`` (e.g. on Google Drive),
skips completed jobs automatically, resumes interrupted jobs at their exact step, cleans CUDA /
TorchDynamo caches between jobs, respects ``--max-minutes``, and optionally launches
``evaluate_benchmark.py`` automatically once all queued jobs finish.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import json
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

# Allow direct invocation as `python scripts/experiment_supervisor.py`
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import colab_train_blackwell  # noqa: E402
import evaluate_benchmark  # noqa: E402
import train_baselines  # noqa: E402

from fin_jepa.data.databento_etl import build_us_rth_bar_grid  # noqa: E402
from fin_jepa.data.memmap_store import MemmapVolLiquidityStore  # noqa: E402
from fin_jepa.models.encoders import SURFACE_PLANS  # noqa: E402
from fin_jepa.runtime.resilient_io import PauseSignalGuard, ResumableLedger, atomic_write_json  # noqa: E402


def _cleanup_between_jobs() -> None:
    """Release CUDA VRAM and TorchDynamo compile caches cleanly between sequential jobs."""
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "reset"):
        torch._dynamo.reset()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def validate_market_shards(paths: list[Path], contract: dict[str, Any]) -> None:
    """Reject missing months and empty or malformed v3 data before a paper sweep."""
    required = {(asset, month) for asset in contract["assets"] for month in contract["months"]}
    seen: set[tuple[str, str]] = set()
    for path in paths:
        store = MemmapVolLiquidityStore(path)
        store.require_current()
        m, s, mask, micro, rv, spread = store.open_arrays(verify_checksums=True)
        ts = store.open_bar_timestamps_ms(m)
        month = datetime.fromtimestamp(m.start_ts_ms / 1000, tz=UTC).strftime("%Y-%m")
        key = (m.asset_id, month)
        if key in seen or key not in required:
            raise ValueError(f"Duplicate or unexpected market shard: {key}")
        seen.add(key)
        if (m.bar_minutes, m.n_k, m.n_tau, m.c_surf, m.l_sub, m.c_micro) != (5, 16, 12, 4, 32, 8):
            raise ValueError(f"Unexpected paper grid or channel layout: {path}")
        if (
            m.trading_bars_per_day != contract["bars_per_day"]
            or not m.valid_bars
            or not np.all(np.diff(ts) > 0)
            or not np.any(mask)
            or not np.array_equal(mask > 0, s[:, 0] > 0)
            or not np.any(s[:, 3])
            or not np.any(micro[:, :, 6])
            or np.any(rv <= 0)
            or np.any(spread <= 0)
        ):
            raise ValueError(f"Invalid timestamps, labels or missing exposures: {path}")
        first = np.datetime64(month, "M")
        after = first + np.timedelta64(1, "M")
        if contract["bars_per_day"] == 288:
            expected = np.arange(
                first.astype("datetime64[ms]").astype(int),
                after.astype("datetime64[ms]").astype(int),
                300000,
                dtype=np.int64,
            )
        else:
            if not m.has_bar_timestamps:
                raise ValueError(f"Missing equity session timestamps: {path}")
            expected = build_us_rth_bar_grid(f"{month}-01", f"{after}-01")[0] // 1_000_000
        if not np.array_equal(ts, expected):
            raise ValueError(f"Incomplete or off-session study month: {path}")
    if required != seen:
        raise ValueError(f"Missing market shards: {sorted(required - seen)}")


def _source_digest() -> str:
    """Bind resumes to the implementation, independent of OS line endings."""
    root = _SCRIPTS_DIR.parent
    digest = hashlib.sha256()
    for pattern in ("src/fin_jepa/**/*.py", "native/*.cpp", "scripts/*.py"):
        for path in sorted(root.glob(pattern)):
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(path.read_text(encoding="utf-8").encode())
    return digest.hexdigest()


def run_supervisor(
    *,
    queue_path: Path | str,
    state_dir: Path | str,
    memmap_dir: str | None = None,
    memmap_dirs: list[str] | None = None,
    val_fraction: float = 0.0,
    test_fraction: float = 0.0,
    purge_bars: int = 96,
    eval_every: int = 100,
    max_minutes: float | None = None,
    cpu: bool = False,
    no_compile: bool = False,
    auto_benchmark: bool = False,
    benchmark_output_dir: Path | str | None = None,
    prefer_final: bool = True,
    bootstrap_reps: int = 10_000,
    max_eval_windows: int = 2048,
    surface_plan: str = "reference",
    validation_only: bool = False,
) -> dict[str, Any]:
    if surface_plan not in SURFACE_PLANS:
        raise ValueError(f"Unknown surface plan: {surface_plan}")
    queue_cfg = yaml.safe_load(Path(queue_path).read_text(encoding="utf-8"))
    base_config = str(queue_cfg.get("base_config", "configs/navl_aw_jepa_8m.yaml"))
    jobs: list[dict[str, Any]] = list(queue_cfg.get("jobs", []))

    root = Path(state_dir)
    root.mkdir(parents=True, exist_ok=True)
    # Validate ahead of ledger skips, including when every old job is marked done.
    paths = colab_train_blackwell.resolve_shard_dirs(memmap_dir, memmap_dirs)
    if not jobs or len({job["id"] for job in jobs}) != len(jobs):
        raise ValueError("A sweep requires unique job IDs and at least one job")
    if "paper_data" in queue_cfg:
        validate_market_shards(paths, queue_cfg["paper_data"])
        if not (val_fraction > 0 and test_fraction > 0 and purge_bars >= 68):
            raise ValueError("Paper sweeps require purged train, validation and test splits")
        prefer_final = queue_cfg["paper_data"]["checkpoint"] == "final"
    manifests = [MemmapVolLiquidityStore(path).require_current() for path in paths]
    signature = {
        "schema": "fin-jepa-sweep-v3",
        "source_sha256": _source_digest(),
        "surface_plan": surface_plan,
        "queue": queue_cfg,
        "config": yaml.safe_load(Path(base_config).read_text(encoding="utf-8")),
        "splits": [val_fraction, test_fraction, purge_bars, eval_every],
        "shards": [dataclasses.asdict(m) for m in manifests],
        "evaluation": [prefer_final, bootstrap_reps, max_eval_windows, bool(validation_only)],
    }
    receipt = root / "sweep.json"
    if receipt.exists():
        if json.loads(receipt.read_text(encoding="utf-8")) != signature:
            raise ValueError("Sweep configuration or shards changed. Use a new state directory.")
    elif (root / "supervisor_state.json").exists() or (root / "checkpoints").exists():
        raise ValueError("Unversioned supervisor state. Use a new state directory.")
    else:
        atomic_write_json(receipt, signature)
    ledger = ResumableLedger(root / "supervisor_state.json")
    t_global = time.monotonic()

    completed = 0
    paused = 0
    failed = 0

    with PauseSignalGuard() as guard:
        for job in jobs:
            job_id = str(job["id"])
            if ledger.is_done(job_id):
                if "paper_data" in queue_cfg:
                    suffix = "*.resume.pt" if prefer_final else "*.best.pt"
                    if not any((root / "checkpoints" / job_id).glob(suffix)):
                        raise ValueError(f"Missing {suffix} for completed job {job_id}")
                completed += 1
                continue
            if guard.pause_requested:
                paused += 1
                break

            remaining_minutes: float | None = None
            if max_minutes is not None:
                elapsed_min = (time.monotonic() - t_global) / 60.0
                remaining_minutes = float(max_minutes) - elapsed_min
                if remaining_minutes <= 0.05:
                    paused += 1
                    break

            is_baseline = str(job.get("kind", "navl_aw_jepa")) == "baseline"
            cli_args: list[str] = []
            if is_baseline:
                cli_args += ["--model", str(job["model"])]
            cli_args += [
                "--config",
                base_config,
                "--surface-plan",
                surface_plan,
                "--preset",
                str(job.get("preset", "base_8m")),
                "--regularizer",
                str(job.get("regularizer", "polar_reg")),
                "--transition-loss",
                str(job.get("transition_loss", "ou_gmm" if is_baseline else "aw2")),
                "--modality",
                str(job.get("modality", "multimodal")),
                "--batch-size",
                str(int(job.get("batch_size", 512))),
                "--max-steps",
                str(int(job.get("max_steps", 200))),
                "--seed",
                str(int(job.get("seed", 13))),
                "--output-dir",
                str(root / "checkpoints" / job_id),
                "--checkpoint-every",
                str(int(job.get("checkpoint_every", 500))),
                "--checkpoint-minutes",
                str(float(job.get("checkpoint_minutes", 5.0))),
                "--log-every",
                str(int(job.get("log_every", 25))),
                "--val-fraction",
                str(float(job.get("val_fraction", val_fraction))),
                "--test-fraction",
                str(float(job.get("test_fraction", test_fraction))),
                "--purge-bars",
                str(int(job.get("purge_bars", purge_bars))),
                "--eval-every",
                str(int(job.get("eval_every", eval_every))),
                "--resume",
            ]
            if "polar_weight" in job:
                cli_args += ["--polar-weight", str(float(job["polar_weight"]))]
            if not is_baseline:
                if "target_init_norm" in job and job["target_init_norm"] is not None:
                    cli_args += ["--target-init-norm", str(float(job["target_init_norm"]))]
                if "auto_grad_ratio" in job and job["auto_grad_ratio"] is not None:
                    cli_args += ["--auto-grad-ratio", str(float(job["auto_grad_ratio"]))]
                if "grad_calib_batches" in job and job["grad_calib_batches"] is not None:
                    cli_args += ["--grad-calib-batches", str(int(job["grad_calib_batches"]))]
                if "polar_weight_schedule" in job and job["polar_weight_schedule"] is not None:
                    cli_args += ["--polar-weight-schedule", str(job["polar_weight_schedule"])]
                if "polar_schedule_mode" in job and job["polar_schedule_mode"] is not None:
                    cli_args += ["--polar-schedule-mode", str(job["polar_schedule_mode"])]
                if "lr_schedule" in job and job["lr_schedule"] is not None:
                    cli_args += ["--lr-schedule", str(job["lr_schedule"])]
                if "lr_hold_steps" in job and job["lr_hold_steps"] is not None:
                    cli_args += ["--lr-hold-steps", str(int(job["lr_hold_steps"]))]
                if "ema_warmup_steps" in job and job["ema_warmup_steps"] is not None:
                    cli_args += ["--ema-warmup-steps", str(int(job["ema_warmup_steps"]))]
            if validation_only or bool(job.get("validation_only", False)):
                cli_args.append("--validation-only")
            if "surface_head" in job:
                cli_args += ["--surface-head", str(job["surface_head"])]
            if bool(job.get("use_har_context", False)):
                cli_args.append("--use-har-context")
            if bool(job.get("use_surface_anchor", False)):
                cli_args.append("--use-surface-anchor")
            if memmap_dirs:
                cli_args += ["--memmap-dirs", *memmap_dirs]
            elif memmap_dir:
                cli_args += ["--memmap-dir", memmap_dir]
            elif "synthetic_steps" in job:
                cli_args += ["--synthetic-steps", str(int(job["synthetic_steps"]))]
            if remaining_minutes is not None:
                cli_args += ["--max-minutes", f"{remaining_minutes:.4f}"]
            if cpu:
                cli_args.append("--cpu")
            if no_compile:
                cli_args.append("--no-compile")

            ledger.mark(job_id, "in_progress")
            try:
                if is_baseline:
                    summary = train_baselines.run_training(
                        train_baselines.build_parser().parse_args(cli_args)
                    )
                else:
                    summary = colab_train_blackwell.run_training(
                        colab_train_blackwell.build_parser().parse_args(cli_args)
                    )
            except Exception as exc:
                ledger.mark(job_id, "failed", extra={"error": repr(exc)})
                print(
                    json.dumps({"event": "job_failed", "job_id": job_id, "error": repr(exc)}),
                    flush=True,
                )
                traceback.print_exc()
                failed += 1
                _cleanup_between_jobs()
                continue

            _cleanup_between_jobs()
            status = str(summary.get("status", "failed"))
            if status == "completed":
                ledger.mark(job_id, "done", extra=summary)
                completed += 1
            elif status.startswith("paused"):
                ledger.mark(job_id, status, extra=summary)
                paused += 1
                break
            else:
                ledger.mark(job_id, status, extra=summary)
                failed += 1

    remaining = len(jobs) - completed - failed
    benchmark_done = False
    bench_out = Path(benchmark_output_dir) if benchmark_output_dir else (root / "paper_benchmark")

    if auto_benchmark and completed == len(jobs) and completed > 0:
        if not ledger.is_done("__paper_benchmark__"):
            job_ids = [str(j["id"]) for j in jobs]
            eval_args = [
                "--config",
                base_config,
                "--surface-plan",
                surface_plan,
                "--checkpoints-dir",
                str(root / "checkpoints"),
                "--only-subdirs",
                *job_ids,
                "--val-fraction",
                str(float(val_fraction)),
                "--test-fraction",
                str(float(test_fraction)),
                "--purge-bars",
                str(int(purge_bars)),
                "--bootstrap-reps",
                str(int(bootstrap_reps)),
                "--max-eval-windows",
                str(int(max_eval_windows)),
                "--output-dir",
                str(bench_out),
            ]
            if "paper_data" in queue_cfg:
                if validation_only:
                    eval_args += [
                        "--eval-split",
                        "val",
                        "--block-len",
                        str(queue_cfg["paper_data"]["block_len"]),
                    ]
                else:
                    eval_args += [
                        "--strict-paper",
                        "--block-len",
                        str(queue_cfg["paper_data"]["block_len"]),
                    ]
            elif validation_only:
                eval_args += ["--eval-split", "val"]
            if queue_cfg.get("primary_name"):
                eval_args += ["--primary-name", str(queue_cfg["primary_name"])]
            if prefer_final:
                eval_args.append("--prefer-final")
            if memmap_dirs:
                eval_args += ["--memmap-dirs", *memmap_dirs]
            elif memmap_dir:
                eval_args += ["--memmap-dir", memmap_dir]
            elif jobs and "synthetic_steps" in jobs[0]:
                eval_args += ["--synthetic-steps", str(int(jobs[0]["synthetic_steps"]))]
            if cpu:
                eval_args.append("--cpu")
            evaluate_benchmark.run_benchmark(
                evaluate_benchmark.build_parser().parse_args(eval_args)
            )
            ledger.mark(
                "__paper_benchmark__",
                "done",
                extra={"output_dir": str(bench_out)},
            )
            benchmark_done = True
            _cleanup_between_jobs()
        else:
            if not (bench_out / "paper_results.json").exists():
                raise ValueError("Completed benchmark has no results in the selected directory")
            benchmark_done = True

    report = {
        "total_jobs": len(jobs),
        "completed": completed,
        "paused": paused,
        "failed": failed,
        "remaining": remaining,
        "benchmark_done": benchmark_done,
        "benchmark_output_dir": str(bench_out) if auto_benchmark else None,
        "ledger_path": str(ledger.path),
    }
    print(json.dumps({"event": "supervisor_summary", **report}, indent=2))
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pausable multi-run NAVL-AW-JEPA supervisor")
    parser.add_argument("--queue", default="configs/v3_queue_8m.yaml")
    parser.add_argument("--state-dir", default="runs/supervisor_v3")
    parser.add_argument("--memmap-dir", default=None)
    parser.add_argument("--memmap-dirs", nargs="+", default=None)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--purge-bars", type=int, default=96)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--auto-benchmark", action="store_true")
    parser.add_argument("--benchmark-output-dir", default=None)
    parser.add_argument("--prefer-final", action="store_true")
    parser.add_argument("--bootstrap-reps", type=int, default=10_000)
    parser.add_argument("--max-eval-windows", type=int, default=2048)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="Exploratory mode: never evaluate on held-out test during training or benchmark.",
    )
    parser.add_argument("--surface-plan", choices=list(SURFACE_PLANS), default="reference")
    args = parser.parse_args(argv)
    report = run_supervisor(
        queue_path=args.queue,
        state_dir=args.state_dir,
        memmap_dir=args.memmap_dir,
        memmap_dirs=args.memmap_dirs,
        val_fraction=float(args.val_fraction),
        test_fraction=float(args.test_fraction),
        purge_bars=int(args.purge_bars),
        eval_every=int(args.eval_every),
        max_minutes=args.max_minutes,
        cpu=bool(args.cpu),
        no_compile=bool(args.no_compile),
        surface_plan=args.surface_plan,
        auto_benchmark=bool(args.auto_benchmark),
        benchmark_output_dir=args.benchmark_output_dir,
        prefer_final=bool(args.prefer_final),
        bootstrap_reps=int(args.bootstrap_reps),
        max_eval_windows=int(args.max_eval_windows),
        validation_only=bool(args.validation_only),
    )
    if report["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
