"""Wall-clock speedup benchmark: C++20/OpenMP native core & resident batcher vs Python/SciPy."""

from __future__ import annotations

import json
import time

import numpy as np
import torch

from fin_jepa.data.memmap_store import GPUResidentVolLiquidityBatcher
from fin_jepa.kernels.triton_ops import is_triton_available
from fin_jepa.native.accel import (
    bs_implied_vol_fast,
    is_native_available,
    moving_block_bootstrap_fast,
    scattering_logsig_fast,
)
from fin_jepa.surface.no_arbitrage import bs_greeks


def main() -> None:
    rng = np.random.default_rng(13)
    results: dict[str, object] = {
        "cpp20_openmp_loaded": is_native_available(),
        "triton_cuda_active": is_triton_available(),
    }

    # 1. Black-Scholes IV solver benchmark (100k quotes C++ vs 5k quotes SciPy scaled to 100k)
    n_cpp = 100_000
    n_py = 2_000
    spots = rng.uniform(80.0, 500.0, size=n_cpp)
    strikes = spots * np.exp(rng.uniform(-0.25, 0.25, size=n_cpp))
    taus = rng.uniform(2.0 / 365.0, 0.75, size=n_cpp)
    true_iv = rng.uniform(0.10, 0.90, size=n_cpp)
    is_call = rng.integers(0, 2, size=n_cpp, dtype=np.int32)
    prices = (
        bs_greeks(
            torch.from_numpy(spots),
            torch.from_numpy(strikes),
            torch.from_numpy(taus),
            torch.from_numpy(true_iv),
            is_call=torch.from_numpy(is_call.astype(bool)),
        )["price"]
        .numpy()
        .astype(np.float64)
    )

    t0 = time.perf_counter()
    iv_cpp = bs_implied_vol_fast(prices, spots, strikes, taus, is_call)
    dt_cpp = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = bs_implied_vol_fast(
        prices[:n_py], spots[:n_py], strikes[:n_py], taus[:n_py], is_call[:n_py], force_python=True
    )
    dt_py_scaled = (time.perf_counter() - t0) * (n_cpp / n_py)

    intrinsic = np.where(
        is_call == 1, np.maximum(spots - strikes, 0.0), np.maximum(strikes - spots, 0.0)
    )
    invertible = (prices - intrinsic) > 1e-6
    results["bs_iv_100k"] = {
        "cpp_ms": round(dt_cpp * 1000.0, 2),
        "scipy_est_ms": round(dt_py_scaled * 1000.0, 2),
        "speedup_x": round(dt_py_scaled / max(dt_cpp, 1e-9), 1),
        "invertible_pct": round(100.0 * float(invertible.mean()), 2),
        "max_abs_err_invertible": float(np.max(np.abs(iv_cpp[invertible] - true_iv[invertible]))),
    }

    # 2. Multi-scale Haar scattering + Depth-2 Log-Signature (16,384 windows of 32x8)
    windows = rng.normal(size=(16_384, 32, 8)).astype(np.float32)
    t0 = time.perf_counter()
    _ = scattering_logsig_fast(windows, num_scales=3, force_python=False)
    dt_sig_cpp = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = scattering_logsig_fast(windows, num_scales=3, force_python=True)
    dt_sig_py = time.perf_counter() - t0
    results["scattering_logsig_16k"] = {
        "cpp_ms": round(dt_sig_cpp * 1000.0, 2),
        "pytorch_cpu_ms": round(dt_sig_py * 1000.0, 2),
        "speedup_x": round(dt_sig_py / max(dt_sig_cpp, 1e-9), 1),
    }

    # 3. 10,000-replicate fold-stratified moving-block bootstrap (250 paired dates)
    diffs = rng.normal(loc=0.05, scale=0.20, size=250)
    t0 = time.perf_counter()
    _ = moving_block_bootstrap_fast(diffs, (80, 80, 90), block_len=5, n_replicates=10_000)
    dt_boot_cpp = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = moving_block_bootstrap_fast(
        diffs, (80, 80, 90), block_len=5, n_replicates=10_000, force_python=True
    )
    dt_boot_py = time.perf_counter() - t0
    results["bootstrap_10k_reps"] = {
        "cpp_ms": round(dt_boot_cpp * 1000.0, 2),
        "python_ms": round(dt_boot_py * 1000.0, 2),
        "speedup_x": round(dt_boot_py / max(dt_boot_cpp, 1e-9), 1),
    }

    # 4. Resident batcher sampling throughput (batch_size=512)
    t_steps = 512
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batcher = GPUResidentVolLiquidityBatcher(
        surfaces=torch.rand((t_steps, 4, 16, 12)),
        observed_mask=torch.ones((t_steps, 16, 12)),
        micro=torch.randn((t_steps, 32, 8)),
        spot_vol=torch.full((t_steps,), 0.2),
        spreads=torch.full((t_steps,), 2e-4),
        device=dev,
    )
    t0 = time.perf_counter()
    for _ in range(20):
        _ = batcher.sample_batch(512)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt_batch_ms = ((time.perf_counter() - t0) / 20.0) * 1000.0
    results["resident_batch_512_ms"] = round(dt_batch_ms, 2)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
