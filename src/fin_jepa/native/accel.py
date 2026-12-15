"""Typed ctypes bridge to the C++20 + OpenMP native engine (with exact NumPy/SciPy fallbacks)."""

from __future__ import annotations

import contextlib
import ctypes
import os
import platform
import shutil
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np


@dataclass(frozen=True, slots=True)
class BootstrapResult:
    """Fold-stratified moving-block bootstrap estimate."""

    mean: float
    ci_lo: float
    ci_hi: float
    p_two_sided: float
    backend: str  # "cpp_openmp" | "python_fallback"


def _repo_native_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "native"


def _add_mingw_dll_dir() -> None:
    """Register MinGW runtime directory on Windows so libgomp/libstdc++ resolve cleanly."""
    if platform.system() != "Windows" or not hasattr(os, "add_dll_directory"):
        return
    gpp = shutil.which("g++")
    if gpp:
        dll_dir = str(Path(gpp).resolve().parent)
        with contextlib.suppress(OSError):
            os.add_dll_directory(dll_dir)


@lru_cache(maxsize=1)
def _load_native_lib() -> ctypes.CDLL | None:
    ext = ".dll" if platform.system() == "Windows" else ".so"
    prefix = "" if platform.system() == "Windows" else "lib"
    lib_path = _repo_native_dir() / f"{prefix}fin_jepa_native{ext}"
    if not lib_path.exists():
        return None
    _add_mingw_dll_dir()
    try:
        lib = ctypes.CDLL(str(lib_path))
    except OSError:
        return None

    # Never call the old ctypes ABI with new arguments, or silently use v2 labels.
    if not hasattr(lib, "bin_surface_and_gex_batch_v3"):
        return None

    c_dbl_p = ctypes.POINTER(ctypes.c_double)
    c_flt_p = ctypes.POINTER(ctypes.c_float)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_i8_p = ctypes.POINTER(ctypes.c_int8)

    lib.bs_implied_vol_batch.argtypes = [
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_i32_p,
        ctypes.c_double,
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_int32,
        c_dbl_p,
    ]
    lib.bs_implied_vol_batch.restype = None

    lib.bin_surface_and_gex_batch_v3.argtypes = [
        c_i32_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        ctypes.c_double,
        ctypes.c_int64,
        ctypes.c_int32,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        ctypes.c_int32,
        ctypes.c_int32,
        c_flt_p,
        c_flt_p,
        c_flt_p,
    ]
    lib.bin_surface_and_gex_batch_v3.restype = None

    lib.scattering_logsig_batch.argtypes = [
        c_flt_p,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        c_flt_p,
    ]
    lib.scattering_logsig_batch.restype = None

    lib.moving_block_bootstrap.argtypes = [
        c_dbl_p,
        c_i32_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_uint64,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
    ]
    lib.moving_block_bootstrap.restype = None

    if hasattr(lib, "aggregate_bbo_subbars_chunk"):
        lib.aggregate_bbo_subbars_chunk.argtypes = [
            c_i64_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            ctypes.c_int64,
            c_i64_p,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.c_int32,
            c_dbl_p,
            c_i64_p,
            c_dbl_p,
            c_i64_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_i64_p,
        ]
        lib.aggregate_bbo_subbars_chunk.restype = None

    if hasattr(lib, "accumulate_opra_chunk_batch_v3"):
        lib.accumulate_opra_chunk_batch_v3.argtypes = [
            c_i64_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_i64_p,
            c_i32_p,
            c_dbl_p,
            ctypes.c_int64,
            c_i64_p,
            ctypes.c_int32,
            ctypes.c_int64,
            c_i64_p,
            c_dbl_p,
            ctypes.c_int64,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_i64_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_i32_p,
            c_dbl_p,
        ]
        lib.accumulate_opra_chunk_batch_v3.restype = None

    if hasattr(lib, "finalize_surface_accum_batch"):
        lib.finalize_surface_accum_batch.argtypes = [
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_i32_p,
            c_dbl_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            c_flt_p,
            c_flt_p,
            c_flt_p,
        ]
        lib.finalize_surface_accum_batch.restype = None

    if hasattr(lib, "causal_subbar_ffill"):
        lib.causal_subbar_ffill.argtypes = [
            c_dbl_p,
            c_dbl_p,
            c_i8_p,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_double,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
        ]
        lib.causal_subbar_ffill.restype = None

    if hasattr(lib, "causal_ema_stats"):
        lib.causal_ema_stats.argtypes = [
            c_dbl_p,
            ctypes.c_int64,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int32,
            c_dbl_p,
        ]
        lib.causal_ema_stats.restype = None

    return lib


def is_native_available() -> bool:
    """Return True if the compiled C++20/OpenMP library loaded successfully."""
    return _load_native_lib() is not None


def bs_implied_vol_fast(
    prices: np.ndarray,
    spots: np.ndarray,
    strikes: np.ndarray,
    taus: np.ndarray,
    is_call: np.ndarray,
    *,
    rate: float = 0.0,
    tol: float = 1e-9,
    max_iter: int = 64,
    force_python: bool = False,
) -> np.ndarray:
    """Solve Black-Scholes implied volatility across N option quotes (-1.0 for invalid quotes)."""
    p = np.ascontiguousarray(prices, dtype=np.float64)
    s = np.ascontiguousarray(spots, dtype=np.float64)
    k = np.ascontiguousarray(strikes, dtype=np.float64)
    t = np.ascontiguousarray(taus, dtype=np.float64)
    ic = np.ascontiguousarray(is_call, dtype=np.int32)
    n = p.size
    out = np.full(n, -1.0, dtype=np.float64)

    lib = None if force_python else _load_native_lib()
    if lib is not None:
        lib.bs_implied_vol_batch(
            p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            s.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            k.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            t.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ic.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            float(rate),
            int(n),
            float(tol),
            int(max_iter),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return out

    # Pure SciPy fallback
    from scipy.optimize import brentq
    from scipy.special import ndtr

    for i in range(n):
        si, ki, ti, pi, call_i = float(s[i]), float(k[i]), float(t[i]), float(p[i]), int(ic[i])
        if si <= 1e-10 or ki <= 1e-10 or ti <= 1e-10 or pi <= 0.0:
            continue
        disc = float(np.exp(-rate * ti))
        intr = max(si - ki * disc, 0.0) if call_i else max(ki * disc - si, 0.0)
        ub = si if call_i else ki * disc
        if pi <= intr + 1e-12 or pi >= ub - 1e-12:
            continue

        def _err(
            vol: float,
            si: float = si,
            ki: float = ki,
            ti: float = ti,
            pi: float = pi,
            call_i: int = call_i,
            disc: float = disc,
        ) -> float:
            vst = vol * float(np.sqrt(ti))
            d1 = (float(np.log(si / ki)) + (rate + 0.5 * vol * vol) * ti) / vst
            d2 = d1 - vst
            call_p = si * float(ndtr(d1)) - ki * disc * float(ndtr(d2))
            model_p = call_p if call_i else (call_p - si + ki * disc)
            return model_p - pi

        try:
            out[i] = float(brentq(_err, 1e-5, 10.0, xtol=tol, maxiter=max_iter))
        except ValueError:
            out[i] = -1.0
    return out


def _nominal_tenors(edges: np.ndarray, centers: np.ndarray | None) -> np.ndarray:
    """Use actual grid nodes, never edge midpoints on an irregular grid."""
    if (
        edges.ndim != 1
        or len(edges) < 2
        or not np.isfinite(edges).all()
        or (np.diff(edges) <= 0).any()
    ):
        raise ValueError("tau_edges must be finite and strictly increasing")
    if centers is None:
        # Legacy callers with a uniform grid or the default SurfaceGrid.
        from fin_jepa.surface.no_arbitrage import DEFAULT_TAU_DAYS

        default = np.array(DEFAULT_TAU_DAYS) / 365.0
        if len(edges) == len(default) + 1 and np.allclose(
            edges, np.r_[0.0, (default[:-1] + default[1:]) / 2, 1.5 * default[-1]]
        ):
            centers = default
        elif np.allclose(np.diff(edges), edges[1] - edges[0]):
            centers = (edges[:-1] + edges[1:]) / 2
        else:
            raise ValueError("Pass tau_centers explicitly for a custom nonuniform grid")
    tc = np.ascontiguousarray(centers, dtype=np.float64)
    if (
        tc.shape != (len(edges) - 1,)
        or not (np.isfinite(tc) & (tc > 0) & (tc >= edges[:-1]) & (tc < edges[1:])).all()
    ):
        raise ValueError("Each tau_centers node must be positive and within its own bin")
    return tc


def _snapshot_inventory(
    bars: np.ndarray,
    contracts: np.ndarray,
    times: np.ndarray,
    valid: np.ndarray,
    inventory: np.ndarray,
) -> np.ndarray:
    """Mark each contract's closing inventory at its last valid quote within that bar."""
    if contracts.shape != bars.shape or times.shape != bars.shape:
        raise ValueError("Expected one contract ID and timestamp per option row")
    order = np.lexsort((times, contracts, bars))
    # A trade with an unsolvable IV still changes inventory. Use its size but
    # value the position at the most recent valid mark, never at a later bar.
    changed = (np.diff(bars[order]) != 0) | (contracts[order][1:] != contracts[order][:-1])
    out = np.zeros_like(inventory)
    if not order.size:
        return out
    last = np.flatnonzero(np.r_[changed, True])
    first = np.r_[0, last[:-1] + 1]
    mark = np.maximum.accumulate(np.where(valid[order], np.arange(len(order)), -1))[last]
    keep = mark >= first
    out[order[mark[keep]]] = inventory[order[last[keep]]]
    return out


def bin_surface_and_gex_fast(
    time_idx: np.ndarray,
    spots: np.ndarray,
    strikes: np.ndarray,
    taus: np.ndarray,
    ivs: np.ndarray,
    ba_iv_spreads: np.ndarray,
    signed_oi: np.ndarray,
    *,
    n_steps: int,
    k_edges: np.ndarray,
    tau_edges: np.ndarray,
    tau_centers: np.ndarray | None = None,
    contract_ids: np.ndarray | None = None,
    contract_multiplier: float = 100.0,
    timestamps: np.ndarray | None = None,
    force_python: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Grid all IV/spread samples. Supply contract_ids for repeated inventory marks.

    Without IDs each row is assumed to represent a distinct position. With IDs
    input order breaks timestamp ties and serves as time if timestamps are omitted.
    """
    t_i32 = np.ascontiguousarray(time_idx, dtype=np.int32)
    s = np.ascontiguousarray(spots, dtype=np.float64)
    k = np.ascontiguousarray(strikes, dtype=np.float64)
    tau = np.ascontiguousarray(taus, dtype=np.float64)
    iv = np.ascontiguousarray(ivs, dtype=np.float64)
    spd = np.ascontiguousarray(ba_iv_spreads, dtype=np.float64)
    oi = np.ascontiguousarray(signed_oi, dtype=np.float64)
    ke = np.ascontiguousarray(k_edges, dtype=np.float64)
    te = np.ascontiguousarray(tau_edges, dtype=np.float64)
    tc = _nominal_tenors(te, tau_centers)

    if any(x.shape != (t_i32.size,) for x in (t_i32, s, k, tau, iv, spd, oi)):
        raise ValueError("Expected matching one-dimensional option columns")
    oi = np.where(np.isfinite(oi), oi, 0.0)
    if contract_ids is not None:
        times = np.arange(t_i32.size) if timestamps is None else np.asarray(timestamps)
        valid = (s > 0) & (k > 0) & (tau > 0) & (iv > 0) & np.isfinite(iv)
        oi = _snapshot_inventory(t_i32, np.asarray(contract_ids), times, valid, oi)

    n_k = len(ke) - 1
    n_tau = len(te) - 1
    out_surf = np.zeros((n_steps, 4, n_k, n_tau), dtype=np.float32)
    out_mask = np.zeros((n_steps, n_k, n_tau), dtype=np.float32)
    out_gex = np.zeros((n_steps,), dtype=np.float32)

    lib = None if force_python else _load_native_lib()
    if lib is not None:
        lib.bin_surface_and_gex_batch_v3(
            t_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            s.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            k.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            tau.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            iv.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            spd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            oi.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            float(contract_multiplier),
            int(t_i32.size),
            int(n_steps),
            ke.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            te.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            tc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(n_k),
            int(n_tau),
            out_surf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_gex.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out_surf, out_mask, out_gex

    # Pure NumPy fallback
    inv_sqrt2pi = 0.39894228040143267794
    counts = np.zeros((n_steps, n_k, n_tau), dtype=np.int32)
    for r in range(t_i32.size):
        ti_step = int(t_i32[r])
        if ti_step < 0 or ti_step >= n_steps:
            continue
        sr, kr, taur, ivr = float(s[r]), float(k[r]), float(tau[r]), float(iv[r])
        if not (sr > 0.0 and kr > 0.0 and taur > 0.0 and ivr > 0.0 and np.isfinite(ivr)):
            continue
        vst = ivr * np.sqrt(taur)
        d1 = (np.log(sr / kr) + 0.5 * ivr * ivr * taur) / vst
        gam = (inv_sqrt2pi * np.exp(-0.5 * d1 * d1)) / (sr * vst)
        row_gex = float(oi[r]) * float(gam) * contract_multiplier * sr * sr * 0.01
        out_gex[ti_step] += row_gex
        ki = int(np.searchsorted(ke, np.log(kr / sr), side="right")) - 1
        tj = int(np.searchsorted(te, taur, side="right")) - 1
        if 0 <= ki < n_k and 0 <= tj < n_tau:
            out_surf[ti_step, 0, ki, tj] += float(ivr * ivr * tc[tj])
            out_surf[ti_step, 1, ki, tj] += max(float(spd[r]), 0.0)
            out_surf[ti_step, 2, ki, tj] += float(row_gex)
            out_surf[ti_step, 3, ki, tj] += abs(float(oi[r]))
            counts[ti_step, ki, tj] += 1
    valid = counts > 0
    out_mask[valid] = 1.0
    out_surf[:, 0][valid] /= counts[valid]
    out_surf[:, 1][valid] /= counts[valid]
    g_vals = out_surf[:, 2][valid]
    out_surf[:, 2][valid] = np.sign(g_vals) * np.log1p(np.abs(g_vals))
    out_surf[:, 3][valid] = np.log1p(out_surf[:, 3][valid])
    return out_surf, out_mask, out_gex


def scattering_logsig_fast(
    windows: np.ndarray,
    *,
    num_scales: int = 3,
    force_python: bool = False,
) -> np.ndarray:
    """Compute multi-scale Haar scattering + depth-2 Log-Signature for (N, L, C) float32 array."""
    x = np.ascontiguousarray(windows, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError("windows must have shape (N, L, C).")
    n, l_steps, c = x.shape
    n_pairs = (c * (c - 1)) // 2
    out_dim = (2 * num_scales + max(num_scales - 1, 0) + 3) * c + n_pairs
    out = np.zeros((n, out_dim), dtype=np.float32)

    lib = None if force_python else _load_native_lib()
    if lib is not None:
        lib.scattering_logsig_batch(
            x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(n),
            int(l_steps),
            int(c),
            int(num_scales),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out

    import torch

    from fin_jepa.models.encoders import WaveletScatteringLogSig

    mod = WaveletScatteringLogSig(c, num_scales=num_scales)
    with torch.no_grad():
        return np.asarray(mod(torch.from_numpy(x)).numpy(), dtype=np.float32)


def moving_block_bootstrap_fast(
    diffs: np.ndarray,
    fold_sizes: tuple[int, ...],
    *,
    block_len: int = 5,
    n_replicates: int = 10_000,
    seed: int = 13,
    force_python: bool = False,
) -> BootstrapResult:
    """Fold-stratified moving-block bootstrap matching sparse-fin-jepa's statistical contract."""
    d = np.ascontiguousarray(diffs, dtype=np.float64)
    if not fold_sizes or min(fold_sizes) < 1 or block_len < 1 or n_replicates < 1:
        raise ValueError("Require positive fold sizes, block length and replicate count")
    if d.ndim != 1 or not np.isfinite(d).all():
        raise ValueError("Bootstrap differences must form a finite vector")
    offsets = np.zeros(len(fold_sizes) + 1, dtype=np.int32)
    offsets[1:] = np.cumsum(fold_sizes, dtype=np.int32)
    if int(offsets[-1]) != d.size:
        raise ValueError("Sum of fold_sizes must equal len(diffs).")

    lib = None if force_python else _load_native_lib()
    if lib is not None:
        c_mean = ctypes.c_double()
        c_lo = ctypes.c_double()
        c_hi = ctypes.c_double()
        c_p = ctypes.c_double()
        lib.moving_block_bootstrap(
            d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(len(fold_sizes)),
            int(block_len),
            int(n_replicates),
            int(seed),
            ctypes.byref(c_mean),
            ctypes.byref(c_lo),
            ctypes.byref(c_hi),
            ctypes.byref(c_p),
        )
        return BootstrapResult(
            mean=float(c_mean.value),
            ci_lo=float(c_lo.value),
            ci_hi=float(c_hi.value),
            p_two_sided=float(c_p.value),
            backend="cpp_openmp",
        )

    rng = np.random.default_rng(seed)
    obs_mean = float(d.mean())
    centered = d - obs_mean
    boot = np.empty(n_replicates, dtype=np.float64)
    extreme = 0
    for rep in range(n_replicates):
        r_sum = 0.0
        n_sum = 0.0
        for f in range(len(fold_sizes)):
            s0 = int(offsets[f])
            fl = int(offsets[f + 1] - s0)
            bl = min(max(block_len, 1), fl)
            filled = 0
            while filled < fl:
                b0 = int(rng.integers(0, fl - bl + 1))
                take = min(bl, fl - filled)
                r_sum += float(d[s0 + b0 : s0 + b0 + take].sum())
                n_sum += float(centered[s0 + b0 : s0 + b0 + take].sum())
                filled += take
        boot[rep] = r_sum / d.size
        if abs(n_sum / d.size) >= abs(obs_mean):
            extreme += 1
    boot.sort()
    return BootstrapResult(
        mean=obs_mean,
        ci_lo=float(boot[int(0.025 * n_replicates)]),
        ci_hi=float(boot[min(n_replicates - 1, int(0.975 * n_replicates))]),
        p_two_sided=float(1 + extreme) / float(n_replicates + 1),
        backend="python_fallback",
    )


def aggregate_bbo_subbars_chunk_fast(
    ts_ns: np.ndarray,
    bid_px: np.ndarray,
    ask_px: np.ndarray,
    bid_sz: np.ndarray,
    ask_sz: np.ndarray,
    *,
    bar_start_ns: np.ndarray,
    bar_ns: int,
    sub_steps: int,
    prev_state: np.ndarray,
    prev_ts_ns: np.ndarray,
    sub_last_mid: np.ndarray,
    sub_last_ts: np.ndarray,
    sub_spd_sum: np.ndarray,
    sub_imb_sum: np.ndarray,
    sub_ofi_sum: np.ndarray,
    sub_dv_sum: np.ndarray,
    sub_cnt: np.ndarray,
    force_python: bool = False,
) -> None:
    """Stream one BBO/MBP-1 chunk into sub-bar accumulators + stateful Cont-Kukanov OFI."""
    ts = np.ascontiguousarray(ts_ns, dtype=np.int64)
    bp = np.ascontiguousarray(bid_px, dtype=np.float64)
    ap = np.ascontiguousarray(ask_px, dtype=np.float64)
    bq = np.ascontiguousarray(bid_sz, dtype=np.float64)
    aq = np.ascontiguousarray(ask_sz, dtype=np.float64)
    bstarts = np.ascontiguousarray(bar_start_ns, dtype=np.int64)
    n_rows = int(ts.size)
    n_bars = int(bstarts.size)
    if n_rows <= 0 or n_bars <= 0:
        return

    lib = None if force_python else _load_native_lib()
    if lib is not None and hasattr(lib, "aggregate_bbo_subbars_chunk"):
        lib.aggregate_bbo_subbars_chunk(
            ts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            bp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ap.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            bq.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            aq.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n_rows,
            bstarts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            n_bars,
            int(bar_ns),
            int(sub_steps),
            prev_state.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            prev_ts_ns.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            sub_last_mid.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            sub_last_ts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            sub_spd_sum.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            sub_imb_sum.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            sub_ofi_sum.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            sub_dv_sum.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            sub_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )
        return

    # Pure Python/NumPy exact fallback
    has_prev = bool(prev_state[0] > 0.5)
    p_bid, p_ask, p_bq, p_aq = (
        float(prev_state[1]),
        float(prev_state[2]),
        float(prev_state[3]),
        float(prev_state[4]),
    )
    p_ts = int(prev_ts_ns[0])
    for i in range(n_rows):
        t_i = int(ts[i])
        b_i = float(bp[i])
        a_i = float(ap[i])
        if not (np.isfinite(b_i) and np.isfinite(a_i) and b_i > 0.0 and a_i >= b_i and a_i < 1e9):
            continue
        bq_i = float(bq[i]) if (np.isfinite(bq[i]) and bq[i] > 0.0) else 0.0
        aq_i = float(aq[i]) if (np.isfinite(aq[i]) and aq[i] > 0.0) else 0.0
        bar_idx = int(np.searchsorted(bstarts, t_i, side="right")) - 1
        if bar_idx < 0 or bar_idx >= n_bars or t_i >= int(bstarts[bar_idx]) + bar_ns:
            continue
        sub_k = int(((t_i - int(bstarts[bar_idx])) * sub_steps) // bar_ns)
        sub_k = max(0, min(sub_steps - 1, sub_k))
        ofi = 0.0
        if has_prev and t_i >= p_ts and (t_i - p_ts) <= bar_ns:
            db = b_i - p_bid
            da = a_i - p_ask
            e_bid = bq_i if db > 0.0 else ((bq_i - p_bq) if db == 0.0 else -p_bq)
            e_ask = aq_i if da < 0.0 else ((aq_i - p_aq) if da == 0.0 else -p_aq)
            ofi = e_bid - e_ask
        has_prev, p_bid, p_ask, p_bq, p_aq, p_ts = True, b_i, a_i, bq_i, aq_i, t_i
        mid = 0.5 * (b_i + a_i)
        rel_spd = float(np.clip((a_i - b_i) / max(mid, 1e-8), 1e-6, 0.05))
        imb = (bq_i - aq_i) / (bq_i + aq_i + 1e-8)
        slot = bar_idx * sub_steps + sub_k
        if t_i >= int(sub_last_ts[slot]):
            sub_last_ts[slot] = t_i
            sub_last_mid[slot] = mid
        sub_spd_sum[slot] += rel_spd
        sub_imb_sum[slot] += imb
        sub_ofi_sum[slot] += ofi
        sub_dv_sum[slot] += abs(ofi) * mid
        sub_cnt[slot] += 1
    prev_state[:] = [1.0 if has_prev else 0.0, p_bid, p_ask, p_bq, p_aq]
    prev_ts_ns[0] = p_ts


def accumulate_opra_chunk_fast(
    ts_ns: np.ndarray,
    bid_px: np.ndarray,
    ask_px: np.ndarray,
    strikes: np.ndarray,
    expiry_ns: np.ndarray,
    is_call: np.ndarray,
    signed_oi: np.ndarray,
    *,
    bar_start_ns: np.ndarray,
    bar_ns: int,
    spot_ts_ns: np.ndarray,
    spot_mid: np.ndarray,
    k_edges: np.ndarray,
    tau_edges: np.ndarray,
    tau_centers: np.ndarray | None = None,
    contract_ids: np.ndarray | None = None,
    contract_multiplier: float,
    acc_sum_w: np.ndarray,
    acc_sum_spd: np.ndarray,
    acc_sum_gex: np.ndarray,
    acc_sum_abs_oi: np.ndarray,
    acc_cnt: np.ndarray,
    acc_bar_gex: np.ndarray,
    force_python: bool = False,
) -> None:
    """Accumulate a chunk of complete OPRA bars, using one valid mark per contract.

    The DBN reader joins partial bars across chunk boundaries before this call.
    Without instrument IDs, identity is (expiry, strike, call/put) for one underlying.
    """
    ts = np.ascontiguousarray(ts_ns, dtype=np.int64)
    bp = np.ascontiguousarray(bid_px, dtype=np.float64)
    ap = np.ascontiguousarray(ask_px, dtype=np.float64)
    ks = np.ascontiguousarray(strikes, dtype=np.float64)
    ex = np.ascontiguousarray(expiry_ns, dtype=np.int64)
    ic = np.ascontiguousarray(is_call, dtype=np.int32)
    oi = np.ascontiguousarray(signed_oi, dtype=np.float64)
    bstarts = np.ascontiguousarray(bar_start_ns, dtype=np.int64)
    sp_ts = np.ascontiguousarray(spot_ts_ns, dtype=np.int64)
    sp_m = np.ascontiguousarray(spot_mid, dtype=np.float64)
    ke = np.ascontiguousarray(k_edges, dtype=np.float64)
    te = np.ascontiguousarray(tau_edges, dtype=np.float64)
    tc = _nominal_tenors(te, tau_centers)
    n_rows = int(ts.size)
    n_bars = int(bstarts.size)
    n_spot = int(sp_ts.size)
    n_k = int(ke.size) - 1
    n_tau = int(te.size) - 1
    if n_rows <= 0 or n_bars <= 0 or n_spot <= 0:
        return

    if any(x.shape != (n_rows,) for x in (ts, bp, ap, ks, ex, ic, oi)):
        raise ValueError("Expected matching one-dimensional OPRA columns")
    if contract_ids is None:
        _, contract_ids = np.unique(np.rec.fromarrays([ex, ks, ic]), return_inverse=True)
    ids = np.ascontiguousarray(contract_ids, dtype=np.int64)
    if ids.shape != ts.shape:
        raise ValueError("Expected one OPRA contract ID per quote")

    lib = None if force_python else _load_native_lib()
    if lib is not None and hasattr(lib, "accumulate_opra_chunk_batch_v3"):
        lib.accumulate_opra_chunk_batch_v3(
            ts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            bp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ap.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ks.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ex.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ic.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            oi.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n_rows,
            bstarts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            n_bars,
            int(bar_ns),
            sp_ts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            sp_m.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n_spot,
            ke.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            te.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            tc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            n_k,
            n_tau,
            float(contract_multiplier),
            acc_sum_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            acc_sum_spd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            acc_sum_gex.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            acc_sum_abs_oi.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            acc_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            acc_bar_gex.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return

    # Pure Python/NumPy fallback
    inv_sqrt2pi = 0.39894228040143267794
    bar_idx = np.searchsorted(bstarts, ts, side="right") - 1
    in_bar = (bar_idx >= 0) & (bar_idx < n_bars)
    in_bar_ts = np.zeros(n_rows, dtype=bool)
    in_bar_ts[in_bar] = ts[in_bar] < (bstarts[bar_idx[in_bar]] + bar_ns)
    sp_idx = np.searchsorted(sp_ts, ts, side="right") - 1
    valid_sp = sp_idx >= 0
    sp_ok = np.zeros(n_rows, dtype=bool)
    sp_ok[valid_sp] = (ts[valid_sp] - sp_ts[sp_idx[valid_sp]]) <= (3600 * 1_000_000_000)
    tau_arr = (ex - ts).astype(np.float64) / (365.0 * 86_400.0 * 1e9)
    ok = (
        in_bar_ts
        & sp_ok
        & np.isfinite(bp)
        & np.isfinite(ap)
        & (bp > 0.0)
        & (ap >= bp)
        & (ap < 1e9)
        & (ks > 0.0)
        & (tau_arr > 1e-5)
        & (tau_arr <= 5.0)
    )
    if not np.any(ok):
        return
    sel_b = bar_idx[ok]
    sel_s = sp_m[sp_idx[ok]]
    sel_k = ks[ok]
    sel_t = tau_arr[ok]
    sel_bp = bp[ok]
    sel_ap = ap[ok]
    sel_ic = ic[ok]
    sel_oi = np.where(np.isfinite(oi[ok]), oi[ok], 0.0)
    iv_m = bs_implied_vol_fast(
        0.5 * (sel_bp + sel_ap), sel_s, sel_k, sel_t, sel_ic, rate=0.0, force_python=True
    )
    iv_b = bs_implied_vol_fast(sel_bp, sel_s, sel_k, sel_t, sel_ic, rate=0.0, force_python=True)
    iv_a = bs_implied_vol_fast(sel_ap, sel_s, sel_k, sel_t, sel_ic, rate=0.0, force_python=True)
    valid_mark = (iv_m >= 0.005) & (iv_m <= 5.0) & (sel_s > 0)
    # OI is a pre-open snapshot. Invalid quotes never replace a valid mark.
    sel_oi[valid_mark] = _snapshot_inventory(
        sel_b[valid_mark],
        ids[ok][valid_mark],
        ts[ok][valid_mark],
        np.ones(valid_mark.sum(), dtype=bool),
        sel_oi[valid_mark],
    )
    cells = n_k * n_tau
    for r in range(sel_b.size):
        ivr = float(iv_m[r])
        sr = float(sel_s[r])
        kr = float(sel_k[r])
        tr = float(sel_t[r])
        if not (sr > 0.0 and 0.005 <= ivr <= 5.0):
            continue
        spd_r = (
            float(np.clip(iv_a[r] - iv_b[r], 0.0, 5.0)) if (iv_a[r] > 0 and iv_b[r] > 0) else 0.01
        )
        vst = ivr * float(np.sqrt(tr))
        d1 = (float(np.log(sr / kr)) + 0.5 * ivr * ivr * tr) / vst
        gam = (inv_sqrt2pi * float(np.exp(-0.5 * d1 * d1))) / (sr * vst)
        gex_r = float(sel_oi[r]) * gam * contract_multiplier * sr * sr * 0.01
        bi = int(sel_b[r])
        acc_bar_gex[bi] += gex_r
        ki = int(np.searchsorted(ke, float(np.log(kr / sr)), side="right")) - 1
        ti = int(np.searchsorted(te, tr, side="right")) - 1
        if 0 <= ki < n_k and 0 <= ti < n_tau:
            c = bi * cells + ki * n_tau + ti
            acc_sum_w[c] += ivr * ivr * tc[ti]
            acc_sum_spd[c] += spd_r
            acc_sum_gex[c] += gex_r
            acc_sum_abs_oi[c] += abs(float(sel_oi[r]))
            acc_cnt[c] += 1


def finalize_surface_accum_fast(
    acc_sum_w: np.ndarray,
    acc_sum_spd: np.ndarray,
    acc_sum_gex: np.ndarray,
    acc_sum_abs_oi: np.ndarray,
    acc_cnt: np.ndarray,
    acc_bar_gex: np.ndarray,
    *,
    n_bars: int,
    n_k: int,
    n_tau: int,
    force_python: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Finalize streaming double accumulators -> float32 (n_bars, 4, n_k, n_tau), mask, gex."""
    out_surf = np.zeros((n_bars, 4, n_k, n_tau), dtype=np.float32)
    out_mask = np.zeros((n_bars, n_k, n_tau), dtype=np.float32)
    out_gex = np.zeros((n_bars,), dtype=np.float32)
    lib = None if force_python else _load_native_lib()
    if lib is not None and hasattr(lib, "finalize_surface_accum_batch"):
        lib.finalize_surface_accum_batch(
            acc_sum_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            acc_sum_spd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            acc_sum_gex.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            acc_sum_abs_oi.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            acc_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            acc_bar_gex.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(n_bars),
            int(n_k),
            int(n_tau),
            out_surf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_gex.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out_surf, out_mask, out_gex

    cnt3 = acc_cnt.reshape(n_bars, n_k, n_tau)
    valid = cnt3 > 0
    out_mask[valid] = 1.0
    out_gex[:] = acc_bar_gex.astype(np.float32)
    denom = np.where(valid, cnt3, 1).astype(np.float64)
    out_surf[:, 0] = np.where(valid, acc_sum_w.reshape(n_bars, n_k, n_tau) / denom, 0.0).astype(
        np.float32
    )
    out_surf[:, 1] = np.where(valid, acc_sum_spd.reshape(n_bars, n_k, n_tau) / denom, 0.0).astype(
        np.float32
    )
    g3 = acc_sum_gex.reshape(n_bars, n_k, n_tau)
    out_surf[:, 2] = np.where(valid, np.sign(g3) * np.log1p(np.abs(g3)), 0.0).astype(np.float32)
    out_surf[:, 3] = np.where(
        valid, np.log1p(acc_sum_abs_oi.reshape(n_bars, n_k, n_tau)), 0.0
    ).astype(np.float32)
    return out_surf, out_mask, out_gex


def causal_subbar_ffill_fast(
    raw_mid: np.ndarray,
    raw_spd: np.ndarray,
    *,
    session_reset: np.ndarray | None = None,
    max_gap_steps: int = 32,
    default_spread: float = 1.0e-4,
    force_python: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal price/return/spread forward-fill with session-open gap return reset."""
    rm = np.ascontiguousarray(raw_mid, dtype=np.float64)
    rs = np.ascontiguousarray(raw_spd, dtype=np.float64)
    n = int(rm.size)
    out_mid = np.empty(n, dtype=np.float64)
    out_ret = np.zeros(n, dtype=np.float64)
    out_spd = np.empty(n, dtype=np.float64)
    reset_arr = (
        np.ascontiguousarray(session_reset, dtype=np.int8) if session_reset is not None else None
    )

    lib = None if force_python else _load_native_lib()
    if lib is not None and hasattr(lib, "causal_subbar_ffill"):
        reset_ptr = (
            reset_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))
            if reset_arr is not None
            else ctypes.POINTER(ctypes.c_int8)()
        )
        lib.causal_subbar_ffill(
            rm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            rs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            reset_ptr,
            n,
            int(max_gap_steps),
            float(default_spread),
            out_mid.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_ret.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_spd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return out_mid, out_ret, out_spd

    last_p = float("nan")
    last_seen = -1
    last_spd = float(default_spread)
    for i in range(n):
        if reset_arr is not None and reset_arr[i] != 0:
            last_seen = -1
        p = float(rm[i])
        ret_i = 0.0
        if np.isfinite(p) and p > 0.0:
            if np.isfinite(last_p) and last_seen >= 0 and (i - last_seen) <= max_gap_steps:
                ret_i = float(np.clip(np.log(p / last_p), -0.5, 0.5))
            last_p = p
            last_seen = i
            out_mid[i] = p
        else:
            out_mid[i] = last_p if np.isfinite(last_p) else 1.0
        out_ret[i] = ret_i
        s = float(rs[i])
        if np.isfinite(s) and s > 0.0:
            last_spd = s
        out_spd[i] = last_spd
    return out_mid, out_ret, out_spd


def causal_ema_stats_fast(
    x: np.ndarray,
    *,
    halflife: float,
    prior_mean: float,
    prior_std: float = 1.0,
    floor_val: float = 1e-6,
    mode: int = 0,
    force_python: bool = False,
) -> np.ndarray:
    """Strictly causal EMA abs-scale (mode=0) or rolling z-score (mode=1) in C++20."""
    arr = np.ascontiguousarray(x, dtype=np.float64)
    n = int(arr.size)
    out = np.zeros(n, dtype=np.float64)
    if n <= 0:
        return out

    lib = None if force_python else _load_native_lib()
    if lib is not None and hasattr(lib, "causal_ema_stats"):
        lib.causal_ema_stats(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n,
            float(halflife),
            float(prior_mean),
            float(prior_std),
            float(floor_val),
            int(mode),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return out

    alpha = 1.0 - float(np.exp(-np.log(2.0) / max(halflife, 1.0)))
    if mode == 0:
        state = max(abs(float(prior_mean)), float(floor_val))
        for i in range(n):
            v = abs(float(arr[i]))
            if np.isfinite(v):
                state = (1.0 - alpha) * state + alpha * v
            out[i] = max(state, float(floor_val))
    else:
        mean_s = (
            float(prior_mean)
            if np.isfinite(prior_mean)
            else (float(arr[0]) if np.isfinite(arr[0]) else 0.0)
        )
        var_s = max(float(prior_std) ** 2, float(floor_val) ** 2)
        for i in range(n):
            v = float(arr[i])
            if not np.isfinite(v):
                out[i] = 0.0
                continue
            diff = v - mean_s
            mean_s = mean_s + alpha * diff
            var_s = (1.0 - alpha) * (var_s + alpha * diff * diff)
            out[i] = (v - mean_s) / max(float(np.sqrt(max(var_s, 0.0))), float(floor_val))
    return out
