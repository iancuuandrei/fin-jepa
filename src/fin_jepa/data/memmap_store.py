"""Zero-copy memory-mapped tensor store & 96 GB GPU-resident multi-shard purged batcher.

Hardened guarantees:
- Atomic binary + manifest persistence (writes ``manifest.json`` LAST via ``fsync + os.replace``)
  with SHA-256 checksums and three-clock point-in-time provenance;
- Explicit ``valid_bar_mask`` excluding exchange outages, halts, nights, weekends, and holidays;
- Multi-shard concatenation across months & assets into a single 96 GB GPU VRAM pool with
  strict segment isolation (never samples windows bridging across asset seams or time gaps);
- Wall-clock chronological Purged Walk-Forward Train / Val / Test splitting sharing the same
  VRAM pool (zero VRAM duplication, mathematically zero train-target/val-context overlap).
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from fin_jepa.runtime.resilient_io import atomic_write_json

# v3 uses nominal-tenor variance and one exposure snapshot per contract/bar.
SHARD_SCHEMA = "navl-memmap-v3"


@dataclass(frozen=True, slots=True)
class MemmapManifest:
    """Point-in-time three-clock provenance and tensor layout for a memmap shard."""

    schema_version: str
    n_steps: int
    c_surf: int
    n_k: int
    n_tau: int
    l_sub: int
    c_micro: int
    dtype: str
    training_cutoff: str
    market_information_as_of: str
    oi_information_as_of: str
    surfaces_sha256: str
    micro_sha256: str
    valid_bars: int = 0
    has_valid_bar_mask: bool = False
    asset_id: str = "unknown"
    bar_minutes: int = 5
    start_ts_ms: int = 0
    end_ts_ms: int = 0
    bars_per_year: float = 105120.0
    trading_bars_per_day: int = 288
    has_bar_timestamps: bool = False
    auxiliary_sha256: dict[str, str] | None = None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_array(path: Path, arr: np.ndarray) -> None:
    """Write contiguous numpy array to disk atomically (tmp + flush + fsync + os.replace)."""
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("wb") as fh:
            arr.tofile(fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


class MemmapVolLiquidityStore:
    """Zero-copy on-disk binary store for pre-gridded 2D surfaces and microstructure."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)

    @classmethod
    def write(
        cls,
        root: Path | str,
        *,
        surfaces: np.ndarray,
        observed_mask: np.ndarray,
        micro: np.ndarray,
        spot_vol: np.ndarray,
        spreads: np.ndarray,
        training_cutoff: str,
        market_information_as_of: str,
        oi_information_as_of: str,
        storage_dtype: str = "float16",
        valid_bar_mask: np.ndarray | None = None,
        bar_timestamps_ms: np.ndarray | None = None,
        asset_id: str = "unknown",
        bar_minutes: int = 5,
        start_ts_ms: int = 0,
        end_ts_ms: int = 0,
        bars_per_year: float | None = None,
        trading_bars_per_day: int | None = None,
    ) -> MemmapManifest:
        """Atomically persist contiguous memmap tensors + SHA-256 three-clock manifest."""
        out_dir = Path(root)
        out_dir.mkdir(parents=True, exist_ok=True)
        if (out_dir / "manifest.json").exists():
            cls(out_dir).require_current()
        np_dtype = np.float16 if storage_dtype == "float16" else np.float32

        s_arr = np.ascontiguousarray(surfaces, dtype=np_dtype)
        m_arr = np.ascontiguousarray(observed_mask, dtype=np_dtype)
        u_arr = np.ascontiguousarray(micro, dtype=np_dtype)
        v_arr = np.ascontiguousarray(spot_vol, dtype=np.float32)
        p_arr = np.ascontiguousarray(spreads, dtype=np.float32)

        for name, arr in (
            ("surfaces", s_arr),
            ("observed_mask", m_arr),
            ("micro", u_arr),
            ("spot_vol", v_arr),
            ("spreads", p_arr),
        ):
            if not np.isfinite(arr).all():
                raise ValueError(
                    f"Non-finite values detected in memmap array {name!r} ({storage_dtype})."
                )

        if s_arr.ndim != 4 or u_arr.ndim != 3:
            raise ValueError("surfaces must be (T, C_s, N_k, N_tau) and micro (T, L_sub, C_m).")
        n_steps, c_surf, n_k, n_tau = s_arr.shape
        if m_arr.shape != (n_steps, n_k, n_tau) or u_arr.shape[0] != n_steps:
            raise ValueError("Mismatched step/grid shapes across memmap arrays.")

        if v_arr.shape != (n_steps,) or p_arr.shape != (n_steps,):
            raise ValueError("spot_vol and spreads must have one value per bar")
        if valid_bar_mask is None:
            vbm = np.ones((n_steps,), dtype=np.uint8)
        else:
            vbm = np.ascontiguousarray(np.asarray(valid_bar_mask, dtype=np.uint8))
            if vbm.shape != (n_steps,):
                raise ValueError(f"valid_bar_mask must have shape ({n_steps},), got {vbm.shape}.")
            vbm = (vbm > 0).astype(np.uint8)

        surf_path = out_dir / "surfaces.bin"
        mask_path = out_dir / "observed_mask.bin"
        micro_path = out_dir / "micro.bin"
        vol_path = out_dir / "spot_vol.bin"
        spd_path = out_dir / "spreads.bin"
        vbm_path = out_dir / "valid_bar_mask.bin"

        _atomic_write_array(surf_path, s_arr)
        _atomic_write_array(mask_path, m_arr)
        _atomic_write_array(micro_path, u_arr)
        _atomic_write_array(vol_path, v_arr)
        _atomic_write_array(spd_path, p_arr)
        _atomic_write_array(vbm_path, vbm)

        has_ts = False
        if bar_timestamps_ms is not None:
            ts_arr = np.ascontiguousarray(np.asarray(bar_timestamps_ms, dtype=np.int64))
            if ts_arr.shape != (n_steps,):
                raise ValueError(
                    f"bar_timestamps_ms must have shape ({n_steps},), got {ts_arr.shape}."
                )
            _atomic_write_array(out_dir / "bar_timestamps_ms.bin", ts_arr)
            has_ts = True
            if start_ts_ms <= 0 and n_steps > 0:
                start_ts_ms = int(ts_arr[0])
            if end_ts_ms <= 0 and n_steps > 0:
                end_ts_ms = int(ts_arr[-1]) + max(int(bar_minutes), 1) * 60 * 1000

        bmin = max(int(bar_minutes), 1)
        eff_bpy = (
            float(bars_per_year) if bars_per_year is not None else (365.0 * 24.0 * 60.0) / bmin
        )
        eff_tbpd = (
            int(trading_bars_per_day) if trading_bars_per_day is not None else max(1, 1440 // bmin)
        )

        manifest = MemmapManifest(
            schema_version=SHARD_SCHEMA,
            n_steps=int(n_steps),
            c_surf=int(c_surf),
            n_k=int(n_k),
            n_tau=int(n_tau),
            l_sub=int(u_arr.shape[1]),
            c_micro=int(u_arr.shape[2]),
            dtype=storage_dtype,
            training_cutoff=training_cutoff,
            market_information_as_of=market_information_as_of,
            oi_information_as_of=oi_information_as_of,
            surfaces_sha256=_sha256_file(surf_path),
            micro_sha256=_sha256_file(micro_path),
            valid_bars=int(vbm.sum()),
            has_valid_bar_mask=True,
            asset_id=str(asset_id),
            bar_minutes=int(bar_minutes),
            start_ts_ms=int(start_ts_ms),
            end_ts_ms=int(end_ts_ms),
            bars_per_year=eff_bpy,
            trading_bars_per_day=eff_tbpd,
            has_bar_timestamps=has_ts,
            auxiliary_sha256={
                path.name: _sha256_file(path)
                for path in [mask_path, vol_path, spd_path, vbm_path]
                + ([out_dir / "bar_timestamps_ms.bin"] if has_ts else [])
            },
        )
        # Write manifest atomically LAST so incomplete writes never appear ready
        atomic_write_json(out_dir / "manifest.json", asdict(manifest))
        return manifest

    def load_manifest(self, *, verify_checksums: bool = False) -> MemmapManifest:
        raw = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        # Backward compatibility for navl-memmap-v1/v2 manifests lacking newer optional fields
        bmin = max(int(raw.get("bar_minutes", 5)), 1)
        raw.setdefault("valid_bars", int(raw.get("n_steps", 0)))
        raw.setdefault("has_valid_bar_mask", (self.root / "valid_bar_mask.bin").exists())
        raw.setdefault("asset_id", "unknown")
        raw.setdefault("bar_minutes", bmin)
        raw.setdefault("start_ts_ms", 0)
        raw.setdefault("end_ts_ms", 0)
        raw.setdefault("bars_per_year", (365.0 * 24.0 * 60.0) / float(bmin))
        raw.setdefault("trading_bars_per_day", max(1, 1440 // bmin))
        raw.setdefault("has_bar_timestamps", (self.root / "bar_timestamps_ms.bin").exists())
        manifest = MemmapManifest(**raw)
        if verify_checksums:
            if _sha256_file(self.root / "surfaces.bin") != manifest.surfaces_sha256:
                raise ValueError(f"surfaces.bin SHA-256 checksum mismatch in {self.root}.")
            if _sha256_file(self.root / "micro.bin") != manifest.micro_sha256:
                raise ValueError(f"micro.bin SHA-256 checksum mismatch in {self.root}.")
            for filename in (
                "observed_mask.bin",
                "spot_vol.bin",
                "spreads.bin",
                "valid_bar_mask.bin",
                "bar_timestamps_ms.bin",
            ):
                if filename == "bar_timestamps_ms.bin" and not manifest.has_bar_timestamps:
                    continue
                if manifest.schema_version == SHARD_SCHEMA and (
                    not manifest.auxiliary_sha256
                    or _sha256_file(self.root / filename) != manifest.auxiliary_sha256.get(filename)
                ):
                    raise ValueError(f"{filename} SHA-256 checksum mismatch in {self.root}.")
        return manifest

    def require_current(self) -> MemmapManifest:
        """Allow legacy inspection via open_arrays, never train on stale tensor semantics."""
        manifest = self.load_manifest()
        if manifest.schema_version != SHARD_SCHEMA:
            raise ValueError(
                f"{self.root} uses {manifest.schema_version}. Rebuild from raw data into a "
                f"new directory ({SHARD_SCHEMA}) before training or evaluation."
            )
        return manifest

    def open_valid_bar_mask(self, n_steps: int) -> np.ndarray:
        """Return uint8 active-bar mask (1 = active trading bar, 0 = outage/halt/closed)."""
        vbm_path = self.root / "valid_bar_mask.bin"
        if vbm_path.exists():
            arr = np.memmap(vbm_path, mode="r", dtype=np.uint8, shape=(n_steps,))
            return np.array(arr, copy=True)
        return np.ones((n_steps,), dtype=np.uint8)

    def open_bar_timestamps_ms(self, manifest: MemmapManifest) -> np.ndarray:
        """Return exact int64 UTC ms timestamps per bar (or linear fallback for v1 shards)."""
        ts_path = self.root / "bar_timestamps_ms.bin"
        if manifest.has_bar_timestamps and ts_path.exists():
            arr = np.memmap(ts_path, mode="r", dtype=np.int64, shape=(manifest.n_steps,))
            return np.array(arr, copy=True)
        if manifest.start_ts_ms > 0:
            bar_ms = max(manifest.bar_minutes, 1) * 60 * 1000
            return manifest.start_ts_ms + np.arange(manifest.n_steps, dtype=np.int64) * bar_ms
        return np.zeros((manifest.n_steps,), dtype=np.int64)

    def open_arrays(
        self, *, verify_checksums: bool = False
    ) -> tuple[MemmapManifest, np.memmap, np.memmap, np.memmap, np.memmap, np.memmap]:
        """Return zero-copy read-only memmap views of all stored tensors."""
        m = self.load_manifest(verify_checksums=verify_checksums)
        dt = np.float16 if m.dtype == "float16" else np.float32
        surfaces = np.memmap(
            self.root / "surfaces.bin",
            mode="r",
            dtype=dt,
            shape=(m.n_steps, m.c_surf, m.n_k, m.n_tau),
        )
        obs_mask = np.memmap(
            self.root / "observed_mask.bin", mode="r", dtype=dt, shape=(m.n_steps, m.n_k, m.n_tau)
        )
        micro = np.memmap(
            self.root / "micro.bin", mode="r", dtype=dt, shape=(m.n_steps, m.l_sub, m.c_micro)
        )
        spot_vol = np.memmap(
            self.root / "spot_vol.bin", mode="r", dtype=np.float32, shape=(m.n_steps,)
        )
        spreads = np.memmap(
            self.root / "spreads.bin", mode="r", dtype=np.float32, shape=(m.n_steps,)
        )
        return m, surfaces, obs_mask, micro, spot_vol, spreads


def _compute_valid_origins(
    n_steps: int,
    *,
    context_steps: int,
    max_horizon: int,
    valid_bar_mask: Tensor | None,
    segment_ids: Tensor | None,
) -> Tensor:
    """Compute 1D CPU int64 origins where every bar in [o, o + window_len) is valid & contiguous."""
    window_len = context_steps + max_horizon
    max_origin = n_steps - window_len
    if max_origin < 0:
        return torch.empty((0,), dtype=torch.long)

    # Check 1: every bar in [o, o + window_len) has valid_bar_mask == 1 via O(N) prefix sum
    if valid_bar_mask is not None:
        invalid = (valid_bar_mask.cpu().to(torch.int64) == 0).to(torch.int64)
        inv_cs = torch.zeros((n_steps + 1,), dtype=torch.int64)
        inv_cs[1:] = torch.cumsum(invalid, dim=0)
        window_invalid = inv_cs[window_len:] - inv_cs[:-window_len]
        ok = window_invalid == 0
    else:
        ok = torch.ones((max_origin + 1,), dtype=torch.bool)

    # Check 2: zero segment boundary crossings inside [o, o + window_len - 1]
    if segment_ids is not None:
        seg = segment_ids.cpu().to(torch.int64)
        changes = torch.zeros((n_steps,), dtype=torch.int64)
        if n_steps > 1:
            changes[1:] = (seg[1:] != seg[:-1]).to(torch.int64)
        chg_cs = torch.cumsum(changes, dim=0)
        same_seg = chg_cs[window_len - 1 :] == chg_cs[: max_origin + 1]
        ok = ok & same_seg

    return torch.nonzero(ok, as_tuple=False).squeeze(-1).to(torch.long)


def _precompute_causal_har_table(
    *,
    spot_vol: Tensor,
    spreads: Tensor,
    micro: Tensor,
    valid_bar_mask_cpu: Tensor | None,
    segment_ids_cpu: Tensor | None,
    bar_minutes: int,
    trading_bars_per_day: int | None = None,
) -> Tensor:
    """Precompute O(N) strictly causal 12-dim Corsi HAR table (5m/1h/1d/1w + OFI/GEX).

    Bar ``t`` depends ONLY on bars ``<= t`` within the same ``segment_id`` and active bars.
    Adapts automatically to 24/7 Crypto (288 bars/day, 2016/week) vs US Equities RTH
    (78 bars/day, 390/week).
    """
    n_steps = int(spot_vol.shape[0])
    bmin = max(int(bar_minutes), 1)
    tbpd = (
        max(6, int(trading_bars_per_day))
        if trading_bars_per_day is not None
        else max(6, round(1440 / bmin))
    )
    days_per_week = 7 if tbpd >= 200 else 5
    windows = (
        1,
        max(2, round(60 / bmin)),  # 1h (12 bars @ 5m)
        tbpd,  # 1 trading day (288 crypto / 78 US equities)
        max(12, days_per_week * tbpd),  # 1 trading week (2016 crypto / 390 US equities)
    )

    log_rv = torch.log(spot_vol.detach().cpu().float().clamp_min(1e-6))
    log_spd = torch.log(spreads.detach().cpu().float().clamp_min(1e-8))
    valid_f = (
        (valid_bar_mask_cpu > 0).float()
        if valid_bar_mask_cpu is not None
        else torch.ones(n_steps, dtype=torch.float32)
    )
    seg_ids = (
        segment_ids_cpu if segment_ids_cpu is not None else torch.zeros(n_steps, dtype=torch.int64)
    )

    idx = torch.arange(n_steps, dtype=torch.long)
    is_new = torch.zeros(n_steps, dtype=torch.bool)
    if n_steps > 0:
        is_new[0] = True
    if n_steps > 1:
        is_new[1:] = seg_ids[1:] != seg_ids[:-1]
    seg_start, _ = torch.cummax(torch.where(is_new, idx, torch.zeros_like(idx)), dim=0)

    rv_cs = torch.zeros(n_steps + 1, dtype=torch.float64)
    spd_cs = torch.zeros(n_steps + 1, dtype=torch.float64)
    cnt_cs = torch.zeros(n_steps + 1, dtype=torch.float64)
    rv_cs[1:] = torch.cumsum((log_rv * valid_f).double(), dim=0)
    spd_cs[1:] = torch.cumsum((log_spd * valid_f).double(), dim=0)
    cnt_cs[1:] = torch.cumsum(valid_f.double(), dim=0)

    hi = idx + 1
    cols: list[Tensor] = [torch.ones(n_steps, dtype=torch.float32)]
    for series_cs in (rv_cs, spd_cs):
        for w in windows:
            lo = torch.maximum(seg_start, idx - (w - 1))
            num = series_cs[hi] - series_cs[lo]
            den = (cnt_cs[hi] - cnt_cs[lo]).clamp_min(1.0)
            cols.append((num / den).float())

    micro_bar = micro.detach().cpu().float().mean(dim=1)  # (T, C_m)
    cols.append(micro_bar[:, 1])  # OFI
    cols.append(micro_bar[:, 6])  # Dealer GEX
    cols.append(micro_bar[:, 7])  # Neg-GEX stress
    table = torch.stack(cols, dim=-1)  # (T, 12)
    return torch.nan_to_num(table, nan=0.0, posinf=20.0, neginf=-20.0).clamp(-20.0, 20.0)


class GPUResidentVolLiquidityBatcher:
    """Zero-PCIe-overhead batch sampler holding single- or multi-shard folds in GPU VRAM."""

    def __init__(
        self,
        *,
        surfaces: Tensor,
        observed_mask: Tensor,
        micro: Tensor,
        spot_vol: Tensor,
        spreads: Tensor,
        context_steps: int = 8,
        horizons: tuple[int, ...] = (1, 4, 15, 60),
        mask_ratio: float = 0.55,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        valid_bar_mask: Tensor | None = None,
        segment_ids: Tensor | None = None,
        bar_timestamps_ms: Tensor | None = None,
        bar_minutes: int = 5,
        bars_per_year: float | None = None,
        trading_bars_per_day: int | None = None,
        asset_names: tuple[str, ...] = (),
        bar_asset_ids: Tensor | None = None,
        origin_indices: Tensor | None = None,
        har_features_all: Tensor | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.dtype = dtype
        self.context_steps = int(context_steps)
        self.horizons = tuple(int(h) for h in horizons)
        self.mask_ratio = float(mask_ratio)
        self.bar_minutes = max(int(bar_minutes), 1)
        self.bars_per_year = (
            float(bars_per_year)
            if bars_per_year is not None
            else (365.0 * 24.0 * 60.0) / float(self.bar_minutes)
        )
        self.trading_bars_per_day = (
            max(6, int(trading_bars_per_day))
            if trading_bars_per_day is not None
            else max(6, round(1440 / self.bar_minutes))
        )
        self.asset_names = tuple(asset_names)
        self.bar_asset_ids_cpu: Tensor | None = (
            bar_asset_ids.cpu().to(torch.int64) if bar_asset_ids is not None else None
        )

        self.surfaces = surfaces.to(device=self.device, dtype=self.dtype)
        self.observed_mask = observed_mask.to(device=self.device, dtype=self.dtype)
        self.micro = micro.to(device=self.device, dtype=self.dtype)
        self.spot_vol = spot_vol.to(device=self.device, dtype=torch.float32).clamp_min(1e-6)
        self.spreads = spreads.to(device=self.device, dtype=torch.float32).clamp_min(1e-8)

        self.n_steps = int(self.surfaces.shape[0])
        self.max_horizon = max(self.horizons)
        self.window_len = self.context_steps + self.max_horizon
        self.bar_timestamps_ms: Tensor | None = (
            bar_timestamps_ms.cpu().to(torch.int64) if bar_timestamps_ms is not None else None
        )
        self.segment_ids_cpu: Tensor | None = (
            segment_ids.cpu().to(torch.int64) if segment_ids is not None else None
        )
        self.valid_bar_mask_cpu: Tensor | None = (
            valid_bar_mask.cpu().to(torch.uint8) if valid_bar_mask is not None else None
        )

        if origin_indices is not None:
            valid_orig_cpu = origin_indices.cpu().to(torch.long)
        else:
            valid_orig_cpu = _compute_valid_origins(
                self.n_steps,
                context_steps=self.context_steps,
                max_horizon=self.max_horizon,
                valid_bar_mask=self.valid_bar_mask_cpu,
                segment_ids=self.segment_ids_cpu,
            )

        if valid_orig_cpu.numel() <= 0:
            active_cnt = (
                int(self.valid_bar_mask_cpu.sum().item())
                if self.valid_bar_mask_cpu is not None
                else self.n_steps
            )
            raise ValueError(
                f"No contiguous valid training windows found (n_steps={self.n_steps}, "
                f"active_bars={active_cnt}, required_window={self.window_len}). "
                "Provide longer contiguous trading history or shorter horizons."
            )

        self.valid_origin_indices_cpu = valid_orig_cpu
        self.valid_origin_indices = valid_orig_cpu.to(device=self.device)
        self.valid_origins = int(valid_orig_cpu.numel())

        self.ctx_offsets = torch.arange(self.context_steps, device=self.device)
        self.fut_offsets = torch.tensor(
            [self.context_steps - 1 + h for h in self.horizons], device=self.device
        )
        if har_features_all is not None:
            self.har_features_all = har_features_all.to(device=self.device, dtype=torch.float32)
        else:
            self.har_features_all = _precompute_causal_har_table(
                spot_vol=self.spot_vol,
                spreads=self.spreads,
                micro=self.micro,
                valid_bar_mask_cpu=self.valid_bar_mask_cpu,
                segment_ids_cpu=self.segment_ids_cpu,
                bar_minutes=self.bar_minutes,
                trading_bars_per_day=self.trading_bars_per_day,
            ).to(device=self.device, dtype=torch.float32)

    def with_origins(self, origin_indices: Tensor) -> GPUResidentVolLiquidityBatcher:
        """Create a zero-copy view sharing the exact GPU VRAM pool over a disjoint origin subset."""
        return GPUResidentVolLiquidityBatcher(
            surfaces=self.surfaces,
            observed_mask=self.observed_mask,
            micro=self.micro,
            spot_vol=self.spot_vol,
            spreads=self.spreads,
            context_steps=self.context_steps,
            horizons=self.horizons,
            mask_ratio=self.mask_ratio,
            device=self.device,
            dtype=self.dtype,
            valid_bar_mask=self.valid_bar_mask_cpu,
            segment_ids=self.segment_ids_cpu,
            bar_timestamps_ms=self.bar_timestamps_ms,
            bar_minutes=self.bar_minutes,
            bars_per_year=self.bars_per_year,
            trading_bars_per_day=self.trading_bars_per_day,
            asset_names=self.asset_names,
            bar_asset_ids=self.bar_asset_ids_cpu,
            origin_indices=origin_indices,
            har_features_all=self.har_features_all,
        )

    def filter_by_asset(self, asset_name: str) -> GPUResidentVolLiquidityBatcher | None:
        """Return zero-copy view restricted to origins belonging to one asset (e.g. BTC or SPY)."""
        if self.bar_asset_ids_cpu is None or asset_name not in self.asset_names:
            return None
        aid = self.asset_names.index(asset_name)
        mask = self.bar_asset_ids_cpu[self.valid_origin_indices_cpu] == aid
        if int(mask.sum().item()) <= 0:
            return None
        return self.with_origins(self.valid_origin_indices_cpu[mask])

    def build_purged_walkforward_splits(
        self,
        *,
        val_fraction: float = 0.15,
        test_fraction: float = 0.10,
        purge_bars: int | None = None,
    ) -> dict[str, GPUResidentVolLiquidityBatcher]:
        """Partition origins chronologically into purged Train / Val / Test zero-copy views.

        Enforces strict temporal separation across ALL assets simultaneously when wall-clock
        timestamps are present (preventing cross-asset contemporaneous leakage AND overnight /
        weekend equity target leakage): every training window's furthest target timestamp ends
        strictly BEFORE ``val_start_key``, and every validation window's furthest target ends
        strictly BEFORE ``test_start_key``.
        """
        if val_fraction < 0.0 or test_fraction < 0.0 or (val_fraction + test_fraction) >= 0.8:
            raise ValueError("val_fraction + test_fraction must be in [0.0, 0.8).")

        min_purge = max(int(purge_bars or 0), self.window_len)
        origins = self.valid_origin_indices_cpu
        n_orig = int(origins.numel())

        use_timestamps = self.bar_timestamps_ms is not None and bool(
            (self.bar_timestamps_ms > 0).all().item()
        )
        if use_timestamps and self.bar_timestamps_ms is not None:
            keys = self.bar_timestamps_ms[origins]
            end_keys = self.bar_timestamps_ms[origins + (self.window_len - 1)]
            gap_units = int(min_purge * self.bar_minutes * 60 * 1000)
        else:
            keys = origins
            end_keys = origins + (self.window_len - 1)
            gap_units = int(min_purge)

        sorted_keys, _ = torch.sort(keys)
        train_frac = 1.0 - val_fraction - test_fraction
        train_cut_idx = max(1, min(n_orig - 1, int(round(train_frac * n_orig))))
        val_cut_idx = max(
            train_cut_idx,
            min(n_orig - 1, int(round((train_frac + val_fraction) * n_orig))),
        )

        val_start_key = int(sorted_keys[train_cut_idx].item())
        test_start_key = int(sorted_keys[val_cut_idx].item())

        splits: dict[str, GPUResidentVolLiquidityBatcher] = {}
        if val_fraction == 0.0 and test_fraction == 0.0:
            splits["train"] = self
            return splits

        train_mask = (end_keys < val_start_key) & (keys <= (val_start_key - gap_units))
        if int(train_mask.sum().item()) <= 0:
            raise ValueError(
                f"Purged walk-forward split left 0 training origins (n_origins={n_orig}, "
                f"purge_bars={min_purge}). Supply more bars or reduce val/test fractions."
            )
        splits["train"] = self.with_origins(origins[train_mask])

        if val_fraction > 0.0:
            if test_fraction > 0.0:
                val_mask = (
                    (keys >= val_start_key)
                    & (end_keys < test_start_key)
                    & (keys <= (test_start_key - gap_units))
                )
            else:
                val_mask = keys >= val_start_key
            if int(val_mask.sum().item()) > 0:
                splits["val"] = self.with_origins(origins[val_mask])

        if test_fraction > 0.0:
            test_mask = keys >= test_start_key
            if int(test_mask.sum().item()) > 0:
                splits["test"] = self.with_origins(origins[test_mask])

        return splits

    @classmethod
    def from_memmap(
        cls,
        store: MemmapVolLiquidityStore | Path | str,
        *,
        context_steps: int = 8,
        horizons: tuple[int, ...] = (1, 4, 15, 60),
        mask_ratio: float = 0.55,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        verify_checksums: bool = False,
    ) -> GPUResidentVolLiquidityBatcher:
        return cls.from_memmaps(
            [store],
            context_steps=context_steps,
            horizons=horizons,
            mask_ratio=mask_ratio,
            device=device,
            dtype=dtype,
            verify_checksums=verify_checksums,
        )

    @classmethod
    def from_memmaps(
        cls,
        stores: Sequence[MemmapVolLiquidityStore | Path | str],
        *,
        context_steps: int = 8,
        horizons: tuple[int, ...] = (1, 4, 15, 60),
        mask_ratio: float = 0.55,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        verify_checksums: bool = True,
    ) -> GPUResidentVolLiquidityBatcher:
        """Load and concatenate 1..N memmap shards into one VRAM pool with segment isolation."""
        if not stores:
            raise ValueError("stores must contain at least one MemmapVolLiquidityStore directory.")

        resolved = [
            s if isinstance(s, MemmapVolLiquidityStore) else MemmapVolLiquidityStore(s)
            for s in stores
        ]
        loaded: list[
            tuple[
                MemmapManifest,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
            ]
        ] = []
        for st in resolved:
            st.require_current()
            manifest, s_mm, om_mm, u_mm, v_mm, p_mm = st.open_arrays(
                verify_checksums=verify_checksums
            )
            vbm_arr = st.open_valid_bar_mask(manifest.n_steps)
            ts_arr = st.open_bar_timestamps_ms(manifest)
            loaded.append(
                (
                    manifest,
                    np.array(s_mm, copy=True),
                    np.array(om_mm, copy=True),
                    np.array(u_mm, copy=True),
                    np.array(v_mm, copy=True),
                    np.array(p_mm, copy=True),
                    vbm_arr,
                    ts_arr,
                )
            )

        # Sort by (asset_id, start_ts_ms) so consecutive months of the same asset align cleanly
        loaded.sort(key=lambda item: (item[0].asset_id, item[0].start_ts_ms))

        ref = loaded[0][0]
        surf_list: list[np.ndarray] = []
        om_list: list[np.ndarray] = []
        micro_list: list[np.ndarray] = []
        vol_list: list[np.ndarray] = []
        spd_list: list[np.ndarray] = []
        vbm_list: list[np.ndarray] = []
        seg_list: list[np.ndarray] = []
        ts_list: list[np.ndarray] = []
        asset_id_list: list[np.ndarray] = []
        asset_name_to_idx: dict[str, int] = {}

        cur_seg = 0
        prev_asset: str | None = None
        prev_end_ms = 0
        prev_tbpd = ref.trading_bars_per_day

        for idx, (m, s, om, u, v, p, vbm, ts_arr) in enumerate(loaded):
            if (m.bar_minutes, m.trading_bars_per_day, m.bars_per_year) != (
                ref.bar_minutes,
                ref.trading_bars_per_day,
                ref.bars_per_year,
            ):
                raise ValueError("Mixed bar frequencies or trading calendars in shard pool")
            if (m.c_surf, m.n_k, m.n_tau, m.l_sub, m.c_micro) != (
                ref.c_surf,
                ref.n_k,
                ref.n_tau,
                ref.l_sub,
                ref.c_micro,
            ):
                raise ValueError(
                    f"Incompatible shard tensor shapes in shard {idx} ({m.asset_id}): "
                    f"expected {(ref.c_surf, ref.n_k, ref.n_tau, ref.l_sub, ref.c_micro)}, "
                    f"got {(m.c_surf, m.n_k, m.n_tau, m.l_sub, m.c_micro)}."
                )

            bar_ms = max(m.bar_minutes, 1) * 60 * 1000
            if idx > 0:
                same_asset = (
                    prev_asset is not None and m.asset_id == prev_asset and m.asset_id != "unknown"
                )
                # RTH equities (<200 bars/day) naturally span weekend/holiday seams (<= 5 days);
                # 24/7 crypto shards require <= 1.5 bars between consecutive months.
                is_rth = m.trading_bars_per_day < 200 and prev_tbpd < 200
                max_seam_gap_ms = 5 * 86_400 * 1000 if is_rth else int(bar_ms * 1.5)
                gap_ms = m.start_ts_ms - prev_end_ms
                if same_asset and m.start_ts_ms > 0 and prev_end_ms > m.start_ts_ms:
                    raise ValueError(f"Overlapping shards for {m.asset_id}")
                contiguous_time = (
                    m.start_ts_ms > 0
                    and prev_end_ms > 0
                    and (0 <= gap_ms <= max_seam_gap_ms if is_rth else gap_ms == 0)
                )
                if not (same_asset and contiguous_time):
                    cur_seg += 1

            aid = asset_name_to_idx.setdefault(m.asset_id, len(asset_name_to_idx))
            surf_list.append(s)
            om_list.append(om)
            micro_list.append(u)
            vol_list.append(v)
            spd_list.append(p)
            vbm_list.append(vbm)
            seg_list.append(np.full((m.n_steps,), cur_seg, dtype=np.int64))
            ts_list.append(ts_arr)
            asset_id_list.append(np.full((m.n_steps,), aid, dtype=np.int64))

            prev_asset = m.asset_id
            prev_end_ms = m.end_ts_ms
            prev_tbpd = m.trading_bars_per_day

        asset_names = tuple(asset_name_to_idx.keys())
        return cls(
            surfaces=torch.from_numpy(np.concatenate(surf_list, axis=0)),
            observed_mask=torch.from_numpy(np.concatenate(om_list, axis=0)),
            micro=torch.from_numpy(np.concatenate(micro_list, axis=0)),
            spot_vol=torch.from_numpy(np.concatenate(vol_list, axis=0)),
            spreads=torch.from_numpy(np.concatenate(spd_list, axis=0)),
            context_steps=context_steps,
            horizons=horizons,
            mask_ratio=mask_ratio,
            device=device,
            dtype=dtype,
            valid_bar_mask=torch.from_numpy(np.concatenate(vbm_list, axis=0)),
            segment_ids=torch.from_numpy(np.concatenate(seg_list, axis=0)),
            bar_timestamps_ms=torch.from_numpy(np.concatenate(ts_list, axis=0)),
            bar_minutes=ref.bar_minutes,
            bars_per_year=ref.bars_per_year,
            trading_bars_per_day=ref.trading_bars_per_day,
            asset_names=asset_names,
            bar_asset_ids=torch.from_numpy(np.concatenate(asset_id_list, axis=0)),
        )

    @property
    def resident_bytes(self) -> int:
        tensors = (
            self.surfaces,
            self.observed_mask,
            self.micro,
            self.spot_vol,
            self.spreads,
            self.valid_origin_indices,
        )
        return sum(t.numel() * t.element_size() for t in tensors)

    def sample_batch(
        self,
        batch_size: int,
        *,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        """Vectorized single-shot GPU gather producing a complete masked training batch."""
        slot_idx = torch.randint(
            0, self.valid_origins, (batch_size,), device=self.device, generator=generator
        )
        origins = self.valid_origin_indices[slot_idx]
        ctx_idx = origins.unsqueeze(1) + self.ctx_offsets.unsqueeze(0)  # (B, T_ctx)
        fut_idx = origins.unsqueeze(1) + self.fut_offsets.unsqueeze(0)  # (B, H)
        cur_idx = origins + (self.context_steps - 1)  # (B,)

        ctx_surf = self.surfaces[ctx_idx]
        ctx_obs = self.observed_mask[ctx_idx]
        ctx_micro = self.micro[ctx_idx]
        fut_surf = self.surfaces[fut_idx]
        fut_micro = self.micro[fut_idx]

        # Combine real missing-quote mask with random JEPA patch mask
        rand_keep = (
            torch.rand(ctx_obs.shape, device=self.device, generator=generator)
            < (1.0 - self.mask_ratio)
        ).to(self.dtype)
        surface_mask = ctx_obs * rand_keep

        log_rv = torch.log(self.spot_vol[fut_idx] / self.spot_vol[cur_idx].unsqueeze(1))
        log_spd = torch.log(self.spreads[fut_idx] / self.spreads[cur_idx].unsqueeze(1))
        fut_liq = torch.stack((log_rv, log_spd), dim=-1)

        return {
            "context_surface": ctx_surf,
            "context_micro": ctx_micro,
            "context_har": self.har_features_all[cur_idx],
            "surface_mask": surface_mask,
            "future_surface": fut_surf,
            "future_micro": fut_micro,
            "future_liquidity_targets": fut_liq,
        }
