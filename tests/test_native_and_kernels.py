"""Equivalence, gradcheck, and integrity tests for C++20 native engine, Triton ops, and memmap."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from fin_jepa.data.memmap_store import GPUResidentVolLiquidityBatcher, MemmapVolLiquidityStore
from fin_jepa.kernels.triton_ops import fused_entropic_ot_dual, fused_real_diagonal_ssm_scan
from fin_jepa.native.accel import (
    bin_surface_and_gex_fast,
    bs_implied_vol_fast,
    is_native_available,
    moving_block_bootstrap_fast,
    scattering_logsig_fast,
)
from fin_jepa.surface.no_arbitrage import SurfaceGrid, bs_greeks


def test_cpp20_native_library_is_built_and_loaded() -> None:
    assert is_native_available() is True


def test_native_bs_iv_matches_exact_ground_truth_and_scipy() -> None:
    rng = np.random.default_rng(13)
    n = 512
    spots = rng.uniform(80.0, 500.0, size=n)
    strikes = spots * np.exp(rng.uniform(-0.25, 0.25, size=n))
    taus = rng.uniform(2.0 / 365.0, 0.75, size=n)
    true_iv = rng.uniform(0.10, 0.90, size=n)
    is_call = rng.integers(0, 2, size=n, dtype=np.int32)
    rate = 0.03

    prices = (
        bs_greeks(
            torch.from_numpy(spots),
            torch.from_numpy(strikes),
            torch.from_numpy(taus),
            torch.from_numpy(true_iv),
            is_call=torch.from_numpy(is_call.astype(bool)),
            rate=rate,
        )["price"]
        .numpy()
        .astype(np.float64)
    )

    iv_cpp = bs_implied_vol_fast(prices, spots, strikes, taus, is_call, rate=rate)
    iv_py = bs_implied_vol_fast(
        prices[:64], spots[:64], strikes[:64], taus[:64], is_call[:64], rate=rate, force_python=True
    )

    disc = np.exp(-rate * taus)
    intrinsic = np.where(
        is_call == 1,
        np.maximum(spots - strikes * disc, 0.0),
        np.maximum(strikes * disc - spots, 0.0),
    )
    invertible = (prices - intrinsic) > 1e-6
    assert int(invertible.sum()) > int(0.9 * n)
    assert np.all(iv_cpp[invertible] > 0.0)
    assert np.max(np.abs(iv_cpp[invertible] - true_iv[invertible])) < 1e-7
    inv_64 = invertible[:64]
    assert np.max(np.abs(iv_cpp[:64][inv_64] - iv_py[inv_64])) < 1e-7


def test_native_scattering_logsig_matches_pytorch_exact() -> None:
    rng = np.random.default_rng(29)
    windows = rng.normal(size=(64, 32, 8)).astype(np.float32)

    out_cpp = scattering_logsig_fast(windows, num_scales=3, force_python=False)
    out_py = scattering_logsig_fast(windows, num_scales=3, force_python=True)

    assert out_cpp.shape == out_py.shape
    assert np.allclose(out_cpp, out_py, atol=1e-4, rtol=1e-4)


def test_native_surface_and_gex_gridding_shapes_and_values() -> None:
    rng = np.random.default_rng(47)
    grid = SurfaceGrid()
    k_edges = np.linspace(grid.k_min, grid.k_max, grid.n_k + 1)
    tau_edges = np.linspace(0.5 / 365.0, 200.0 / 365.0, grid.n_tau + 1)

    n_rows = 2000
    n_steps = 16
    time_idx = rng.integers(0, n_steps, size=n_rows, dtype=np.int32)
    spots = np.full(n_rows, 450.0)
    strikes = spots * np.exp(rng.uniform(-0.30, 0.20, size=n_rows))
    taus = rng.uniform(1.0 / 365.0, 180.0 / 365.0, size=n_rows)
    ivs = rng.uniform(0.15, 0.45, size=n_rows)
    ba_spd = rng.uniform(0.002, 0.02, size=n_rows)
    signed_oi = rng.normal(loc=-50.0, scale=100.0, size=n_rows)

    surf, mask, gex = bin_surface_and_gex_fast(
        time_idx,
        spots,
        strikes,
        taus,
        ivs,
        ba_spd,
        signed_oi,
        n_steps=n_steps,
        k_edges=k_edges,
        tau_edges=tau_edges,
    )
    assert surf.shape == (n_steps, 4, grid.n_k, grid.n_tau)
    assert mask.shape == (n_steps, grid.n_k, grid.n_tau)
    assert gex.shape == (n_steps,)
    assert np.isfinite(surf).all()
    assert float(mask.sum()) > 0.0
    assert bool((surf[:, 0][mask > 0] > 0.0).all())


def test_native_moving_block_bootstrap_matches_python_distribution() -> None:
    rng = np.random.default_rng(101)
    # Positive signal across 3 folds (80 + 80 + 90 = 250 dates)
    diffs = rng.normal(loc=0.15, scale=0.25, size=250)
    res_cpp = moving_block_bootstrap_fast(
        diffs, (80, 80, 90), block_len=5, n_replicates=4000, seed=13
    )
    res_py = moving_block_bootstrap_fast(
        diffs, (80, 80, 90), block_len=5, n_replicates=4000, seed=13, force_python=True
    )
    assert res_cpp.backend == "cpp_openmp"
    assert res_py.backend == "python_fallback"
    assert abs(res_cpp.mean - res_py.mean) < 1e-12
    assert res_cpp.ci_lo > 0.0
    assert res_cpp.p_two_sided < 0.01
    assert abs(res_cpp.ci_lo - res_py.ci_lo) < 0.02
    assert abs(res_cpp.ci_hi - res_py.ci_hi) < 0.02


def test_envelope_entropic_ot_dual_passes_finite_difference_gradcheck() -> None:
    """Prove exact Envelope Theorem gradient d(OT_eps)/dC = P* via numerical gradcheck."""
    torch.manual_seed(5)
    n, m = 5, 6
    cost = (0.5 + torch.rand(2, n, m, dtype=torch.float64)).requires_grad_(True)
    log_a = torch.full((2, n), -float(np.log(n)), dtype=torch.float64)
    log_b = torch.full((2, m), -float(np.log(m)), dtype=torch.float64)

    def fn(c: torch.Tensor) -> torch.Tensor:
        return fused_entropic_ot_dual(c, log_a, log_b, epsilon=0.2, n_iters=150)

    assert torch.autograd.gradcheck(fn, (cost,), eps=1e-5, atol=1e-4, rtol=1e-3)


def test_fused_ssm_scan_forward_and_backward() -> None:
    torch.manual_seed(9)
    raw_decay = torch.randn(4, 10, 16, requires_grad=True)
    decay = torch.sigmoid(raw_decay)
    drive = torch.randn(4, 10, 16, requires_grad=True)
    out = fused_real_diagonal_ssm_scan(decay, drive)
    assert out.shape == (4, 10, 16)
    out.square().mean().backward()
    assert raw_decay.grad is not None and torch.isfinite(raw_decay.grad).all()
    assert drive.grad is not None and torch.isfinite(drive.grad).all()


def test_memmap_store_checksum_and_gpu_resident_batcher(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    t_steps = 96
    surfaces = rng.uniform(0.01, 0.2, size=(t_steps, 4, 16, 12)).astype(np.float32)
    obs_mask = np.ones((t_steps, 16, 12), dtype=np.float32)
    micro = rng.normal(size=(t_steps, 32, 8)).astype(np.float32)
    spot_vol = rng.uniform(0.15, 0.30, size=(t_steps,)).astype(np.float32)
    spreads = rng.uniform(1e-4, 5e-4, size=(t_steps,)).astype(np.float32)

    manifest = MemmapVolLiquidityStore.write(
        tmp_path,
        surfaces=surfaces,
        observed_mask=obs_mask,
        micro=micro,
        spot_vol=spot_vol,
        spreads=spreads,
        training_cutoff="2024-03-28",
        market_information_as_of="2024-03-28T20:00:00Z",
        oi_information_as_of="2024-03-27",
    )
    assert manifest.n_steps == t_steps

    store = MemmapVolLiquidityStore(tmp_path)
    batcher = GPUResidentVolLiquidityBatcher.from_memmap(
        store, context_steps=8, horizons=(1, 4, 15, 60), verify_checksums=True
    )
    batch = batcher.sample_batch(batch_size=12)
    assert batch["context_surface"].shape == (12, 8, 4, 16, 12)
    assert batch["context_micro"].shape == (12, 8, 32, 8)
    assert batch["future_surface"].shape == (12, 4, 4, 16, 12)
    assert batch["future_liquidity_targets"].shape == (12, 4, 2)

    # Corrupt one byte and ensure checksum verification fails closed
    surf_file = tmp_path / "surfaces.bin"
    raw = bytearray(surf_file.read_bytes())
    raw[0] ^= 0xFF
    surf_file.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        store.load_manifest(verify_checksums=True)
