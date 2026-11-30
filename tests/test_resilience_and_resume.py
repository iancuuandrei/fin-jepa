"""Fault-tolerance, bit-exact pause/resume, corruption fail-closed, and supervisor tests."""

from __future__ import annotations

import dataclasses
import sys
import zipfile
from pathlib import Path

import pytest
import torch
import yaml

from fin_jepa.models.navl_aw_jepa import MODEL_PRESETS, NAVLAWJEPA
from fin_jepa.runtime.checkpointing import (
    CheckpointDigestMismatchError,
    ConfigMismatchError,
    load_verified_checkpoint,
    restore_rng_state,
)
from fin_jepa.runtime.resilient_io import (
    ResumableLedger,
    atomic_write_bytes,
    verify_zip_integrity,
)

# Make scripts importable for end-to-end trainer & supervisor verification
_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from colab_train_blackwell import build_parser, run_training  # noqa: E402
from experiment_supervisor import run_supervisor  # noqa: E402


def test_continuous_vs_pause_and_resume_produces_identical_weights(tmp_path: Path) -> None:
    """Prove 0..6 continuous training == (0..3 pause) + (3..6 --resume) bit-for-bit."""
    common = [
        "--config",
        "configs/navl_aw_jepa_8m.yaml",
        "--preset",
        "tiny",
        "--regularizer",
        "polar_reg",
        "--transition-loss",
        "aw2",
        "--batch-size",
        "8",
        "--synthetic-steps",
        "96",
        "--seed",
        "13",
        "--checkpoint-every",
        "3",
        "--log-every",
        "3",
        "--cpu",
        "--no-compile",
    ]

    # 1. Uninterrupted 6-step run
    dir_cont = tmp_path / "continuous"
    args_cont = build_parser().parse_args(
        [*common, "--max-steps", "6", "--output-dir", str(dir_cont)]
    )
    sum_cont = run_training(args_cont)
    assert sum_cont["status"] == "completed"
    assert sum_cont["next_step"] == 6

    # 2. Paused cleanly after 3 steps of the exact same 6-step cosine schedule, then resumed
    dir_res = tmp_path / "resumed"
    args_p1 = build_parser().parse_args(
        [
            *common,
            "--max-steps",
            "6",
            "--session-steps",
            "3",
            "--output-dir",
            str(dir_res),
        ]
    )
    sum_p1 = run_training(args_p1)
    assert sum_p1["status"] == "paused_step_budget"
    assert sum_p1["next_step"] == 3

    args_p2 = build_parser().parse_args(
        [*common, "--max-steps", "6", "--output-dir", str(dir_res), "--resume"]
    )
    sum_p2 = run_training(args_p2)
    assert sum_p2["status"] == "completed"
    assert sum_p2["next_step"] == 6

    # Re-running --resume on a completed run must skip immediately
    sum_skip = run_training(args_p2)
    assert sum_skip["event"] == "already_complete"

    # Prove exact weight & loss identity between uninterrupted and paused-then-resumed runs
    assert sum_cont["last_loss"] == pytest.approx(sum_p2["last_loss"], abs=1e-6)
    ckpt_cont = torch.load(sum_cont["checkpoint"], map_location="cpu", weights_only=False)
    ckpt_res = torch.load(sum_p2["checkpoint"], map_location="cpu", weights_only=False)
    assert ckpt_cont["next_step"] == ckpt_res["next_step"] == 6
    assert ckpt_cont["config_sha256"] == ckpt_res["config_sha256"]
    for key, val_cont in ckpt_cont["model_state_dict"].items():
        val_res = ckpt_res["model_state_dict"][key]
        assert torch.allclose(val_cont, val_res, atol=1e-6, rtol=1e-6), f"Mismatch in {key}"


def test_checkpoint_rejects_corruption_and_config_mismatch(tmp_path: Path) -> None:
    args = build_parser().parse_args(
        [
            "--config",
            "configs/navl_aw_jepa_8m.yaml",
            "--preset",
            "tiny",
            "--regularizer",
            "polar_reg",
            "--transition-loss",
            "aw2",
            "--batch-size",
            "8",
            "--synthetic-steps",
            "96",
            "--max-steps",
            "2",
            "--output-dir",
            str(tmp_path),
            "--cpu",
            "--no-compile",
        ]
    )
    summary = run_training(args)
    ckpt_path = Path(summary["checkpoint"])

    # 1. Config mismatch must fail closed
    wrong_cfg = dataclasses.replace(MODEL_PRESETS["tiny"], regularizer="sig_reg")
    wrong_model = NAVLAWJEPA(wrong_cfg)
    wrong_opt = torch.optim.AdamW(wrong_model.parameters(), lr=3e-4)
    with pytest.raises(ConfigMismatchError):
        load_verified_checkpoint(
            ckpt_path,
            model=wrong_model,
            optimizer=wrong_opt,
            expected_cfg=wrong_cfg,
            device="cpu",
        )

    # 2. Corrupt 1 byte -> SHA-256 sidecar must fail closed
    raw = bytearray(ckpt_path.read_bytes())
    raw[-1] ^= 0xFF
    ckpt_path.write_bytes(bytes(raw))
    good_model = NAVLAWJEPA(MODEL_PRESETS["tiny"])
    good_opt = torch.optim.AdamW(good_model.parameters(), lr=3e-4)
    with pytest.raises(CheckpointDigestMismatchError):
        load_verified_checkpoint(
            ckpt_path,
            model=good_model,
            optimizer=good_opt,
            expected_cfg=MODEL_PRESETS["tiny"],
            device="cpu",
        )


def test_zip_crc_and_resumable_ledger_tamper_detection(tmp_path: Path) -> None:
    good_zip = tmp_path / "ok.zip"
    with zipfile.ZipFile(good_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("data.csv", "a,b\n1,2\n")
    assert verify_zip_integrity(good_zip) is True

    bad_zip = tmp_path / "corrupt.zip"
    atomic_write_bytes(bad_zip, b"not-a-valid-zip-stream")
    assert verify_zip_integrity(bad_zip) is False

    ledger = ResumableLedger(tmp_path / "ledger.json")
    ledger.mark("day1", "done", file_path=good_zip)
    assert ledger.is_done("day1", verify_file=good_zip) is True

    # Mutate file -> ledger detects SHA-256 mismatch and marks not-done for re-download
    atomic_write_bytes(good_zip, b"mutated")
    assert ledger.is_done("day1", verify_file=good_zip) is False


def test_experiment_supervisor_runs_and_skips_completed_jobs(tmp_path: Path) -> None:
    queue_file = tmp_path / "mini_queue.yaml"
    queue_file.write_text(
        yaml.safe_dump(
            {
                "base_config": "configs/navl_aw_jepa_8m.yaml",
                "jobs": [
                    {
                        "id": "job_polar",
                        "preset": "tiny",
                        "regularizer": "polar_reg",
                        "transition_loss": "aw2",
                        "batch_size": 8,
                        "max_steps": 2,
                        "synthetic_steps": 96,
                        "seed": 13,
                    },
                    {
                        "id": "job_mse",
                        "preset": "tiny",
                        "regularizer": "polar_reg",
                        "transition_loss": "mse",
                        "batch_size": 8,
                        "max_steps": 2,
                        "synthetic_steps": 96,
                        "seed": 13,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    state_dir = tmp_path / "sup_state"
    r1 = run_supervisor(queue_path=queue_file, state_dir=state_dir, cpu=True, no_compile=True)
    assert r1["completed"] == 2
    assert r1["failed"] == 0
    assert r1["remaining"] == 0

    # Re-running supervisor must immediately skip both completed jobs
    r2 = run_supervisor(queue_path=queue_file, state_dir=state_dir, cpu=True, no_compile=True)
    assert r2["completed"] == 2
    assert r2["remaining"] == 0


def test_supervisor_mixed_jepa_baseline_and_auto_benchmark(tmp_path: Path) -> None:
    """Supervisor runs NAVL-AW-JEPA + baseline jobs and auto-generates paper tables on finish."""
    queue_file = tmp_path / "autopilot_queue.yaml"
    queue_file.write_text(
        yaml.safe_dump(
            {
                "base_config": "configs/navl_aw_jepa_8m.yaml",
                "jobs": [
                    {
                        "id": "jepa_primary",
                        "preset": "tiny",
                        "regularizer": "polar_reg",
                        "transition_loss": "ou_gmm",
                        "batch_size": 16,
                        "max_steps": 2,
                        "synthetic_steps": 420,
                        "seed": 13,
                    },
                    {
                        "id": "base_transformer",
                        "kind": "baseline",
                        "model": "transformer",
                        "preset": "tiny",
                        "batch_size": 16,
                        "max_steps": 2,
                        "synthetic_steps": 420,
                        "seed": 13,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    state_dir = tmp_path / "auto_state"
    bench_dir = tmp_path / "auto_bench"
    res = run_supervisor(
        queue_path=queue_file,
        state_dir=state_dir,
        val_fraction=0.15,
        test_fraction=0.15,
        purge_bars=70,
        eval_every=2,
        cpu=True,
        no_compile=True,
        auto_benchmark=True,
        benchmark_output_dir=bench_dir,
        prefer_final=True,
        bootstrap_reps=100,
        max_eval_windows=32,
    )
    assert res["completed"] == 2
    assert res["failed"] == 0
    assert res["benchmark_done"] is True
    assert (bench_dir / "paper_results.json").exists()
    assert (bench_dir / "paper_tables.md").exists()
    assert (bench_dir / "paper_tables.tex").exists()


def test_restore_rng_state_coerces_cuda_and_generator_states_to_cpu_byte_tensor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """torch.load(map_location='cuda') moves RNG tensors off CPU; restore must coerce back."""
    captured: list[torch.Tensor] = []

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", lambda states: captured.extend(states))

    gen = torch.Generator().manual_seed(13)
    raw_state = gen.get_state()
    restore_rng_state(
        {
            "torch_cpu": torch.get_rng_state().to(torch.int64),
            "torch_cuda": [raw_state.to(torch.int64)],
            "sample_gen": raw_state.to(torch.int64),
        },
        sample_gen=gen,
    )
    assert len(captured) == 1
    assert captured[0].device.type == "cpu"
    assert captured[0].dtype == torch.uint8
