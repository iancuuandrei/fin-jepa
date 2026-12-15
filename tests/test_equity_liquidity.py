"""Regression checks for the isolated v2 equity-liquidity runner."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from fin_jepa.data.databento_etl import build_us_rth_bar_grid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import equity_liquidity as study  # noqa: E402


def _archive(root: Path) -> None:
    for asset in study.ASSETS:
        for month in range(8, 12):
            folder = root / f"{asset.lower()}_2024_{month:02}"
            folder.mkdir()
            ts = build_us_rth_bar_grid(f"2024-{month:02}-01", f"2024-{month + 1:02}-01")[0] // 10**6
            if month == 11:
                ts = np.r_[ts, ts[-1] + 300000 * np.arange(1, 37)]
            n = len(ts)
            ts.tofile(folder / "bar_timestamps_ms.bin")
            np.ones(n, dtype="u1").tofile(folder / "valid_bar_mask.bin")
            np.full(n, 0.18, dtype="<f4").tofile(folder / "spot_vol.bin")
            np.full(n, 0.0002, dtype="<f4").tofile(folder / "spreads.bin")
            x = np.zeros((n, 32, 8), dtype="<f2")
            x[..., 6:] = np.nan
            x.tofile(folder / "micro.bin")
            meta = dict(
                asset_id=asset,
                bar_minutes=5,
                schema_version="navl-memmap-v2",
                valid_bars=n,
                n_steps=n,
                l_sub=32,
                c_micro=8,
                dtype="float16",
                has_bar_timestamps=True,
                has_valid_bar_mask=True,
                trading_bars_per_day=78,
                micro_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
            )
            (folder / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")


def test_archive_omits_surface_and_gamma_data_and_preserves_input(tmp_path: Path) -> None:
    _archive(tmp_path)
    splits, meta = study.load_data(tmp_path, torch.device("cpu"))
    assert sum(x["excluded"] for x in meta["inputs"]) == 72
    assert sum(x["retained"] for x in meta["inputs"]) == 13188
    pool = splits["train"]
    assert torch.isfinite(pool.micro).all()
    assert not pool.har_features_all[:, -2:].any()
    assert pool.valid_origin_indices_cpu.max() + 67 < pool.n_steps
    for part in splits.values():
        idx = part.valid_origin_indices_cpu
        assert torch.equal(part.bar_asset_ids_cpu[idx], part.bar_asset_ids_cpu[idx + 67])
    b = study._batch(pool, pool.valid_origin_indices[:8])
    assert b["context_micro"].shape[-1] == b["future_micro"].shape[-1] == 6
    m = study.make_model("tiny", "polar_reg")
    result = m(**b)
    assert result["surface_loss"] == 0 and torch.isfinite(result["loss"])
    result["loss"].backward()
    assert torch.isfinite(m.liquidity_head[-1].weight.grad).all()
    assert (tmp_path / "spy_2024_11" / "bar_timestamps_ms.bin").stat().st_size == 1560 * 8


def test_bad_inputs_are_rejected(tmp_path: Path) -> None:
    _archive(tmp_path)
    directory = tmp_path / "qqq_2024_08"
    path = directory / "micro.bin"
    path.write_bytes(bytes(path.stat().st_size))
    with pytest.raises(ValueError, match="checksum"):
        study.load_data(tmp_path, torch.device("cpu"))
    stamps = directory / "bar_timestamps_ms.bin"
    stamps.write_bytes(bytes(stamps.stat().st_size))
    with pytest.raises(ValueError, match="timestamps"):
        study.load_data(tmp_path, torch.device("cpu"))
    with pytest.raises(ValueError, match="outside"):
        study.run(tmp_path, directory, "train", torch.device("cpu"))
