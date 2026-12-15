"""Atomic, checksummed, RNG-exact training checkpoints for seamless Colab pause & resume."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import random
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from fin_jepa.runtime.resilient_io import atomic_write_json, sha256_file

CHECKPOINT_SCHEMA = "navl-resume-v2"


class CheckpointDigestMismatchError(ValueError):
    """Raised when a checkpoint file fails SHA-256 verification against its sidecar receipt."""


class ConfigMismatchError(ValueError):
    """Raised when attempting to resume a checkpoint created under a different model config."""


def config_sha256(cfg: Any) -> str:
    """Compute canonical SHA-256 identity of a dataclass or dict configuration."""
    payload = (
        dataclasses.asdict(cfg)
        if dataclasses.is_dataclass(cfg) and not isinstance(cfg, type)
        else cfg
    )
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def capture_rng_state(sample_gen: torch.Generator | None = None) -> dict[str, Any]:
    """Capture full Python, NumPy, PyTorch CPU/CUDA, and sampler generator RNG states."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    if sample_gen is not None:
        state["sample_gen"] = sample_gen.get_state().cpu()
    return state


def _as_cpu_byte_tensor(state: Any) -> Any:
    """Ensure PyTorch RNG state is a contiguous CPU uint8 ByteTensor (required even for CUDA)."""
    if isinstance(state, torch.Tensor):
        return state.detach().cpu().to(torch.uint8).contiguous()
    return state


def restore_rng_state(
    rng_state: dict[str, Any],
    *,
    sample_gen: torch.Generator | None = None,
) -> None:
    """Restore exact RNG state for bit-reproducible pause & resume on CPU and CUDA."""
    if "python" in rng_state:
        random.setstate(rng_state["python"])
    if "numpy" in rng_state:
        np.random.set_state(rng_state["numpy"])
    if "torch_cpu" in rng_state:
        torch.set_rng_state(_as_cpu_byte_tensor(rng_state["torch_cpu"]))
    if torch.cuda.is_available() and "torch_cuda" in rng_state:
        cuda_states = [_as_cpu_byte_tensor(s) for s in rng_state["torch_cuda"]]
        n_dev = torch.cuda.device_count()
        if n_dev == 0 or len(cuda_states) == n_dev:
            torch.cuda.set_rng_state_all(cuda_states)
        elif cuda_states:
            torch.cuda.set_rng_state(cuda_states[0])
    if sample_gen is not None and "sample_gen" in rng_state:
        # Both CPU and CUDA torch.Generator.set_state() require a CPU ByteTensor.
        sample_gen.set_state(_as_cpu_byte_tensor(rng_state["sample_gen"]))


def save_atomic_checkpoint(
    checkpoint_path: Path | str,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    cfg: Any,
    next_step: int,
    best_loss: float,
    elapsed_seconds: float,
    sample_gen: torch.Generator | None = None,
    status: str = "in_progress",
) -> Path:
    """Atomically persist full continuation state + SHA-256 sidecar receipt.

    Uses temp file + fsync + os.replace so Colab preemption mid-write can NEVER
    corrupt the previous valid checkpoint.
    """
    dest = Path(checkpoint_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cfg_hash = config_sha256(cfg)
    payload: dict[str, Any] = {
        "schema_version": CHECKPOINT_SCHEMA,
        "config": (
            dataclasses.asdict(cfg)
            if dataclasses.is_dataclass(cfg) and not isinstance(cfg, type)
            else cfg
        ),
        "config_sha256": cfg_hash,
        "next_step": int(next_step),
        "best_loss": float(best_loss),
        "elapsed_seconds": float(elapsed_seconds),
        "status": status,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "rng_state": capture_rng_state(sample_gen=sample_gen),
    }

    tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    receipt_path = dest.with_suffix(".receipt.json")
    for attempt in range(3):
        try:
            with tmp.open("wb") as fh:
                torch.save(payload, fh)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, dest)
            atomic_write_json(
                receipt_path,
                {
                    "checkpoint_file": dest.name,
                    "checkpoint_sha256": sha256_file(dest),
                    "config_sha256": cfg_hash,
                    "next_step": int(next_step),
                    "best_loss": float(best_loss),
                    "elapsed_seconds": float(elapsed_seconds),
                    "status": status,
                    "saved_at_utc": datetime.now(tz=UTC).isoformat(),
                },
            )
            return dest
        except OSError:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt >= 2:
                raise
            # Transient Google Drive FUSE hiccup: back off briefly before retrying atomic write
            time.sleep(2.0 * (attempt + 1))
        except Exception:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise
    return dest


def load_verified_checkpoint(
    checkpoint_path: Path | str,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    expected_cfg: Any,
    device: torch.device | str,
    sample_gen: torch.Generator | None = None,
) -> dict[str, Any]:
    """Verify SHA-256 + config identity, restore model/optimizer/RNG, return metadata."""
    dest = Path(checkpoint_path)
    receipt_path = dest.with_suffix(".receipt.json")
    if not dest.exists():
        raise FileNotFoundError(f"Checkpoint not found: {dest}")

    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        actual_sha = sha256_file(dest)
        if actual_sha != receipt.get("checkpoint_sha256"):
            raise CheckpointDigestMismatchError(
                f"Checkpoint {dest} SHA-256 mismatch (corrupted or truncated file)."
            )

    payload: dict[str, Any] = torch.load(dest, map_location=device, weights_only=False)
    if payload.get("schema_version") != CHECKPOINT_SCHEMA:
        raise ConfigMismatchError(
            "Legacy checkpoint. Retrain on corrected shards in a new directory."
        )
    expected_hash = config_sha256(expected_cfg)
    if payload.get("config_sha256") != expected_hash:
        raise ConfigMismatchError(
            "Refusing to resume checkpoint: model/ablation config SHA-256 does not match."
        )

    model.load_state_dict(payload["model_state_dict"])
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    restore_rng_state(payload.get("rng_state", {}), sample_gen=sample_gen)
    return {
        "next_step": int(payload["next_step"]),
        "best_loss": float(payload["best_loss"]),
        "elapsed_seconds": float(payload.get("elapsed_seconds", 0.0)),
        "status": str(payload.get("status", "in_progress")),
    }
