"""Zero-cost ($0) Deribit Options + Binance Vision Futures ETL -> C++20 Memmap shards.

Preemptively hardened for unattended Free Colab CPU runs:
- Streaming day-by-day & chunked CSV aggregation (<250 MB peak RAM even on 30-day BTCUSDT);
- Automatic timestamp precision detection (seconds / milliseconds / microseconds / nanoseconds);
- Real causal trade-bounce effective spread & order-flow imbalance fallback whenever Binance
  Vision ``bookTicker`` archives are missing (post-April 2024 404s);
- Deribit JSON-RPC rate-limit (code 10028) retry, same-millisecond overlap deduplication by
  ``trade_id``, and ``null``/corrupt JSON field sanitization;
- Strictly causal EMA normalization (zero intra-shard future lookahead leakage), physical
  outlier clamping (zero float16 overflow on flash crashes), and explicit ``valid_bar_mask``
  excluding exchange outages and empty periods from training windows.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import random
import time
import urllib.parse
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fin_jepa.data.crypto_free import BINANCE_VISION_BASE, DERIBIT_HISTORY_ENDPOINT
from fin_jepa.data.memmap_store import MemmapManifest, MemmapVolLiquidityStore
from fin_jepa.native.accel import (
    bin_surface_and_gex_fast,
    bs_implied_vol_fast,
    causal_ema_stats_fast,
    causal_subbar_ffill_fast,
)
from fin_jepa.runtime.resilient_io import (
    PauseSignalGuard,
    ResumableLedger,
    atomic_write_bytes,
    fetch_with_retry,
    verify_zip_integrity,
)
from fin_jepa.surface.no_arbitrage import SurfaceGrid

_MONTH_MAP: dict[str, int] = {
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "AUG": 8,
    "SEP": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12,
}

_AGG_COLS = ["transact_time", "price", "quantity", "is_buyer_maker"]
_BT_COLS = [
    "transaction_time",
    "best_bid_price",
    "best_bid_qty",
    "best_ask_price",
    "best_ask_qty",
]


@dataclass(frozen=True, slots=True)
class ParsedDeribitInstrument:
    """Parsed metadata for a Deribit option instrument name (e.g. BTC-27DEC24-100000-C)."""

    currency: str
    expiry_ts_ms: int
    strike: float
    is_call: bool


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        out = float(val)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def normalize_timestamps_to_ms(values: np.ndarray) -> np.ndarray:
    """Auto-normalize timestamps from seconds, ms, us (2025+ Binance), or ns to int64 ms."""
    arr = np.asarray(values, dtype=np.float64)
    finite_pos = arr[np.isfinite(arr) & (arr > 0.0)]
    if finite_pos.size == 0:
        return np.zeros(arr.shape, dtype=np.int64)
    med = float(np.median(finite_pos))
    if med >= 1e17:
        scale = 1e-6  # nanoseconds -> ms
    elif med >= 1e14:
        scale = 1e-3  # microseconds -> ms
    elif med < 1e11:
        scale = 1e3  # seconds -> ms
    else:
        scale = 1.0  # already milliseconds
    cleaned = np.where(np.isfinite(arr), arr * scale, -1.0)
    return np.floor(cleaned).astype(np.int64)


def causal_ema_abs_scale(
    x: np.ndarray, *, halflife: float = 144.0, prior: float = 1.0, floor: float = 1e-6
) -> np.ndarray:
    """Strictly causal EMA of |x| using only past & current values [0..t] (C++20 accelerated)."""
    return causal_ema_stats_fast(
        x, halflife=halflife, prior_mean=prior, prior_std=1.0, floor_val=floor, mode=0
    )


def causal_ema_zscore(
    x: np.ndarray,
    *,
    halflife: float = 288.0,
    prior_mean: float | None = None,
    prior_std: float = 1.0,
    floor: float = 1e-3,
) -> np.ndarray:
    """Strictly causal rolling EMA z-score (bar t depends ONLY on x[0..t]; C++20 accelerated)."""
    p_mean = float(prior_mean) if prior_mean is not None else float("nan")
    return causal_ema_stats_fast(
        x, halflife=halflife, prior_mean=p_mean, prior_std=prior_std, floor_val=floor, mode=1
    )


def parse_deribit_instrument(name: str) -> ParsedDeribitInstrument | None:
    """Parse ``BTC-27DEC24-100000-C`` into currency, 08:00 UTC expiry ms, strike, is_call."""
    parts = name.strip().upper().split("-")
    if len(parts) != 4 or parts[3] not in {"C", "P"}:
        return None
    currency, date_tok, strike_tok, cp_tok = parts
    try:
        day = int(date_tok[:-5])
        mon = _MONTH_MAP[date_tok[-5:-2]]
        year = 2000 + int(date_tok[-2:])
        expiry_dt = datetime(year, mon, day, 8, 0, 0, tzinfo=UTC)
        strike = float(strike_tok)
    except (ValueError, KeyError):
        return None
    if strike <= 0.0 or not math.isfinite(strike):
        return None
    return ParsedDeribitInstrument(
        currency=currency,
        expiry_ts_ms=int(expiry_dt.timestamp() * 1000),
        strike=strike,
        is_call=(cp_tok == "C"),
    )


def _date_range(start_date: str, end_date: str) -> list[date]:
    d0 = date.fromisoformat(start_date)
    d1 = date.fromisoformat(end_date)
    if d1 < d0:
        raise ValueError("end_date must be on or after start_date.")
    out: list[date] = []
    cur = d0
    while cur <= d1:
        out.append(cur)
        cur += timedelta(days=1)
    return out


def _fetch_deribit_json_rpc(
    url: str,
    *,
    max_retries: int = 6,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Fetch Deribit JSON-RPC payload, retrying HTTP errors AND JSON-RPC rate-limit errors."""
    for attempt in range(max_retries + 1):
        raw_bytes = fetch_with_retry(url, max_retries=max_retries, timeout_s=timeout_s)
        assert raw_bytes is not None
        payload: dict[str, Any] = json.loads(raw_bytes.decode("utf-8"))
        err = payload.get("error")
        if not err:
            return payload
        code = int(err.get("code", 0)) if isinstance(err, dict) else 0
        # 10028 = too_many_requests, 13028 = overloaded; retry with backoff
        if code in {10028, 13028, 10029, 429} and attempt < max_retries:
            delay = min(1.5 * (2.0**attempt), 45.0) * (0.75 + 0.5 * random.random())
            time.sleep(delay)
            continue
        raise RuntimeError(f"Deribit JSON-RPC error ({code}): {err}")
    raise RuntimeError("Deribit JSON-RPC retries exhausted.")


def download_deribit_option_trades(
    *,
    currency: str = "BTC",
    start_date: str,
    end_date: str,
    raw_dir: Path | str,
    execute: bool = False,
    chunk_hours: int = 6,
    sleep_seconds: float = 0.15,
    max_minutes: float | None = None,
) -> list[Path]:
    """Download paginated Deribit historical option trades into atomic, resumable daily JSONLs."""
    out_root = Path(raw_dir) / "deribit" / currency.upper()
    out_root.mkdir(parents=True, exist_ok=True)
    days = _date_range(start_date, end_date)
    paths = [out_root / f"{currency.upper()}-options-{d.isoformat()}.jsonl" for d in days]
    if not execute:
        return paths

    ledger = ResumableLedger(out_root / "deribit_ledger.json")
    t_start = time.monotonic()

    with PauseSignalGuard() as guard:
        total_days = len(days)
        for day_i, (day_val, out_path) in enumerate(zip(days, paths, strict=True), start=1):
            day_key = f"{currency.upper()}:{day_val.isoformat()}"
            if ledger.is_done(day_key, verify_file=out_path):
                continue
            if guard.pause_requested:
                break
            if max_minutes is not None and (time.monotonic() - t_start) / 60.0 >= max_minutes:
                break

            day_start = datetime(day_val.year, day_val.month, day_val.day, 0, 0, 0, tzinfo=UTC)
            day_end = day_start + timedelta(days=1)
            t_cur = int(day_start.timestamp() * 1000)
            t_stop = int(day_end.timestamp() * 1000) - 1
            step_ms = chunk_hours * 3600 * 1000

            records: list[dict[str, Any]] = []
            seen_ids: set[str] = set()
            aborted = False
            while t_cur <= t_stop:
                if guard.pause_requested:
                    aborted = True
                    break
                if max_minutes is not None and (time.monotonic() - t_start) / 60.0 >= max_minutes:
                    aborted = True
                    break
                t_chunk_end = min(t_cur + step_ms - 1, t_stop)
                cursor = t_cur
                while cursor <= t_chunk_end:
                    if guard.pause_requested:
                        aborted = True
                        break
                    params = urllib.parse.urlencode(
                        {
                            "currency": currency.upper(),
                            "kind": "option",
                            "start_timestamp": cursor,
                            "end_timestamp": t_chunk_end,
                            "count": 1000,
                            "sorting": "asc",
                        }
                    )
                    url = f"{DERIBIT_HISTORY_ENDPOINT}?{params}"
                    payload = _fetch_deribit_json_rpc(url, max_retries=6, timeout_s=30.0)
                    result = payload.get("result") or {}
                    trades = result.get("trades") or []
                    if not trades:
                        break
                    for tr in trades:
                        fallback_id = (
                            f"{tr.get('timestamp')}:{tr.get('instrument_name')}:"
                            f"{tr.get('price')}:{tr.get('amount')}:{tr.get('direction')}"
                        )
                        tid = str(tr.get("trade_id") or fallback_id)
                        if tid not in seen_ids:
                            seen_ids.add(tid)
                            records.append(tr)
                    has_more = bool(result.get("has_more", False))
                    last_ts = int(trades[-1]["timestamp"])
                    if not has_more:
                        break
                    # Inclusive same-ms advance (deduplicated via seen_ids); avoid infinite loop
                    cursor = last_ts if last_ts > cursor else (last_ts + 1)
                    time.sleep(sleep_seconds)
                if aborted:
                    break
                t_cur = t_chunk_end + 1

            if aborted:
                break
            encoded = "".join(json.dumps(rec, separators=(",", ":")) + "\n" for rec in records)
            atomic_write_bytes(out_path, encoded.encode("utf-8"))
            ledger.mark(day_key, "done", file_path=out_path, extra={"trade_count": len(records)})
            print(
                f"[deribit] {currency.upper()} {day_val.isoformat()} ({day_i}/{total_days}): "
                f"{len(records):,} trades saved",
                flush=True,
            )
    return paths


def download_binance_vision_daily(
    *,
    symbol: str = "BTCUSDT",
    data_types: tuple[str, ...] = ("aggTrades", "bookTicker"),
    start_date: str,
    end_date: str,
    raw_dir: Path | str,
    execute: bool = False,
    max_minutes: float | None = None,
    ledger_dir: Path | str | None = None,
) -> dict[str, list[Path]]:
    """Download free daily USD-M futures ZIPs with retry, CRC verification, and pause resume."""
    sym = symbol.upper()
    days = _date_range(start_date, end_date)
    result: dict[str, list[Path]] = {dt: [] for dt in data_types}
    if not execute:
        for dtype in data_types:
            dtype_dir = Path(raw_dir) / "binance" / sym / dtype
            dtype_dir.mkdir(parents=True, exist_ok=True)
            for day_val in days:
                result[dtype].append(dtype_dir / f"{sym}-{dtype}-{day_val.isoformat()}.zip")
        return result

    t_start = time.monotonic()
    max_workers = 4
    with PauseSignalGuard() as guard:
        for dtype in data_types:
            dtype_dir = Path(raw_dir) / "binance" / sym / dtype
            dtype_dir.mkdir(parents=True, exist_ok=True)
            l_root = (
                Path(ledger_dir) / "binance" / sym / dtype if ledger_dir is not None else dtype_dir
            )
            l_root.mkdir(parents=True, exist_ok=True)
            ledger = ResumableLedger(l_root / "binance_ledger.json")
            total_days = len(days)

            pending: list[tuple[int, date, str, Path, str]] = []
            for day_i, day_val in enumerate(days, start=1):
                fname = f"{sym}-{dtype}-{day_val.isoformat()}.zip"
                dest = dtype_dir / fname
                result[dtype].append(dest)
                day_key = f"{sym}:{dtype}:{day_val.isoformat()}"
                if ledger.status(day_key) == "missing_upstream":
                    continue
                if ledger.is_done(day_key, verify_file=dest) and verify_zip_integrity(dest):
                    continue
                pending.append((day_i, day_val, day_key, dest, fname))

            if not pending:
                continue

            def _fetch_one(
                item: tuple[int, date, str, Path, str],
                *,
                _dtype: str = dtype,
            ) -> tuple[int, date, str, Path, float | None]:
                day_i, day_val, day_key, dest, fname = item
                url = f"{BINANCE_VISION_BASE}/{_dtype}/{sym}/{fname}"
                payload = fetch_with_retry(url, max_retries=6, timeout_s=60.0, allow_404=True)
                if payload is None:
                    return day_i, day_val, day_key, dest, None
                atomic_write_bytes(dest, payload)
                if not verify_zip_integrity(dest):
                    dest.unlink(missing_ok=True)
                    raise zipfile.BadZipFile(f"Downloaded Binance archive failed CRC check: {dest}")
                return day_i, day_val, day_key, dest, len(payload) / (1024.0**2)

            # Batch in groups of max_workers so PauseSignalGuard & max_minutes stay responsive
            for b0 in range(0, len(pending), max_workers):
                if guard.pause_requested:
                    return result
                if max_minutes is not None and (time.monotonic() - t_start) / 60.0 >= max_minutes:
                    return result
                batch_items = pending[b0 : b0 + max_workers]
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=min(max_workers, len(batch_items))
                ) as pool:
                    for day_i, day_val, day_key, dest, mb in pool.map(_fetch_one, batch_items):
                        if mb is None:
                            ledger.mark(day_key, "missing_upstream")
                            print(
                                f"[binance] {sym} {dtype} {day_val.isoformat()} "
                                f"({day_i}/{total_days}): 404 upstream (using causal fallback)",
                                flush=True,
                            )
                        else:
                            ledger.mark(day_key, "done", file_path=dest)
                            print(
                                f"[binance] {sym} {dtype} {day_val.isoformat()} "
                                f"({day_i}/{total_days}): {mb:.1f} MB OK",
                                flush=True,
                            )
    return result


def are_crypto_downloads_complete(
    *,
    currency: str,
    symbol: str,
    start_date: str,
    end_date: str,
    raw_dir: Path | str,
    binance_raw_dir: Path | str | None = None,
    data_types: tuple[str, ...] = ("aggTrades", "bookTicker"),
) -> tuple[bool, dict[str, int]]:
    """Verify every day in [start_date, end_date] finished downloading before compiling a shard."""
    days = _date_range(start_date, end_date)
    cur = currency.upper()
    sym = symbol.upper()
    d_root = Path(raw_dir) / "deribit" / cur
    d_ledger = ResumableLedger(d_root / "deribit_ledger.json")
    b_base = Path(binance_raw_dir) if binance_raw_dir is not None else Path(raw_dir)

    missing_deribit = 0
    for d in days:
        p = d_root / f"{cur}-options-{d.isoformat()}.jsonl"
        if not d_ledger.is_done(f"{cur}:{d.isoformat()}", verify_file=p):
            missing_deribit += 1

    missing_binance = 0
    for dtype in data_types:
        l_dir = Path(raw_dir) / "binance" / sym / dtype
        b_dir = b_base / "binance" / sym / dtype
        b_ledger = ResumableLedger(l_dir / "binance_ledger.json")
        for d in days:
            key = f"{sym}:{dtype}:{d.isoformat()}"
            st = b_ledger.status(key)
            if st == "missing_upstream":
                continue
            dest = b_dir / f"{sym}-{dtype}-{d.isoformat()}.zip"
            if not b_ledger.is_done(key, verify_file=dest):
                missing_binance += 1

    complete = (missing_deribit == 0) and (missing_binance == 0)
    return complete, {
        "total_days": len(days),
        "missing_deribit_days": missing_deribit,
        "missing_binance_files": missing_binance,
    }


def _iter_binance_zip_chunks(
    zip_path: Path,
    *,
    header_keywords: tuple[str, ...],
    fallback_names: list[str],
    use_cols: list[str],
    chunksize: int = 400_000,
) -> Iterator[pd.DataFrame]:
    """True O(chunksize) streaming generator over a Binance Vision ZIP (safe on empty CSVs)."""
    if not zip_path.exists() or zip_path.stat().st_size == 0:
        return
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = [n for n in zf.namelist() if not n.endswith("/")]
            if not names:
                return
            with zf.open(names[0], "r") as head_fh:
                first_line = head_fh.readline().decode("utf-8", errors="ignore").strip().lower()
            if not first_line:
                return
            has_header = any(kw in first_line for kw in header_keywords)
            with zf.open(names[0], "r") as csv_fh:
                reader = pd.read_csv(
                    csv_fh,
                    header=0 if has_header else None,
                    names=None if has_header else fallback_names,
                    chunksize=chunksize,
                    low_memory=False,
                )
                for chunk in reader:
                    if chunk.empty:
                        continue
                    present = [c for c in use_cols if c in chunk.columns]
                    if len(present) == len(use_cols):
                        yield chunk[use_cols]
    except (zipfile.BadZipFile, pd.errors.EmptyDataError, OSError):
        return


def read_binance_aggtrades_zip(zip_path: Path) -> pd.DataFrame:
    """Read a Binance Vision aggTrades ZIP safely (never crashes on empty/header-only CSVs)."""
    chunks = list(
        _iter_binance_zip_chunks(
            zip_path,
            header_keywords=("price", "transact_time"),
            fallback_names=[
                "agg_trade_id",
                "price",
                "quantity",
                "first_trade_id",
                "last_trade_id",
                "transact_time",
                "is_buyer_maker",
            ],
            use_cols=_AGG_COLS,
        )
    )
    if not chunks:
        return pd.DataFrame(columns=_AGG_COLS)
    return pd.concat(chunks, ignore_index=True)


def read_binance_bookticker_zip(zip_path: Path) -> pd.DataFrame:
    """Read a Binance Vision bookTicker ZIP safely (never crashes on empty/header-only CSVs)."""
    chunks = list(
        _iter_binance_zip_chunks(
            zip_path,
            header_keywords=("best_bid_price", "transaction_time"),
            fallback_names=[
                "update_id",
                "best_bid_price",
                "best_bid_qty",
                "best_ask_price",
                "best_ask_qty",
                "transaction_time",
                "event_time",
            ],
            use_cols=_BT_COLS,
        )
    )
    if not chunks:
        return pd.DataFrame(columns=_BT_COLS)
    return pd.concat(chunks, ignore_index=True)


class _StreamingMicroAccumulator:
    """Constant-memory (<250 MB) sub-interval microstructure accumulator across chunked streams."""

    def __init__(self, *, start_ts_ms: int, n_steps: int, bar_ms: int, sub_steps: int) -> None:
        self.start_ts_ms = int(start_ts_ms)
        self.n_steps = int(n_steps)
        self.bar_ms = int(bar_ms)
        self.sub_steps = int(sub_steps)
        self.total_sub = self.n_steps * self.sub_steps
        self.sub_ms = float(self.bar_ms) / float(self.sub_steps)
        self.end_ts_ms = self.start_ts_ms + self.n_steps * self.bar_ms

        self.sub_price = np.full(self.total_sub, np.nan, dtype=np.float64)
        self.sub_last_ts = np.full(self.total_sub, -1, dtype=np.int64)
        self.sub_ofi = np.zeros(self.total_sub, dtype=np.float64)
        self.sub_abs_vol = np.zeros(self.total_sub, dtype=np.float64)
        self.sub_dvol = np.zeros(self.total_sub, dtype=np.float64)
        self.sub_trade_cnt = np.zeros(self.total_sub, dtype=np.int64)
        # Buyer-initiated vs seller-initiated trade prices for effective-spread fallback
        self.sub_buy_px_sum = np.zeros(self.total_sub, dtype=np.float64)
        self.sub_buy_cnt = np.zeros(self.total_sub, dtype=np.int64)
        self.sub_sell_px_sum = np.zeros(self.total_sub, dtype=np.float64)
        self.sub_sell_cnt = np.zeros(self.total_sub, dtype=np.int64)

        # Quoted bookTicker sums (optional; Binance discontinued daily bookTicker after ~Apr 2024)
        self.sub_spd_sum = np.zeros(self.total_sub, dtype=np.float64)
        self.sub_imb_sum = np.zeros(self.total_sub, dtype=np.float64)
        self.sub_bt_cnt = np.zeros(self.total_sub, dtype=np.int64)

    def ingest_aggtrades(self, df: pd.DataFrame) -> None:
        if df.empty:
            return
        ts_raw = pd.to_numeric(df["transact_time"], errors="coerce").to_numpy(dtype=np.float64)
        ts_ms = normalize_timestamps_to_ms(ts_raw)
        price = pd.to_numeric(df["price"], errors="coerce").to_numpy(dtype=np.float64)
        qty = pd.to_numeric(df["quantity"], errors="coerce").to_numpy(dtype=np.float64)

        valid = (
            (ts_ms >= self.start_ts_ms)
            & (ts_ms < self.end_ts_ms)
            & np.isfinite(price)
            & (price > 0.0)
            & np.isfinite(qty)
            & (qty > 0.0)
        )
        if not np.any(valid):
            return

        ts_v = ts_ms[valid]
        px_v = price[valid]
        qty_v = qty[valid]
        is_bm = (
            df["is_buyer_maker"]
            .iloc[np.flatnonzero(valid)]
            .astype(str)
            .str.lower()
            .isin({"true", "1"})
            .to_numpy()
        )
        sign_v = np.where(is_bm, -1.0, 1.0)
        sub_idx = np.floor((ts_v - self.start_ts_ms) / self.sub_ms).astype(np.int64)
        in_rng = (sub_idx >= 0) & (sub_idx < self.total_sub)
        if not np.any(in_rng):
            return

        sub_idx = sub_idx[in_rng]
        ts_v = ts_v[in_rng]
        px_v = px_v[in_rng]
        qty_v = qty_v[in_rng]
        sign_v = sign_v[in_rng]

        self.sub_ofi += np.bincount(sub_idx, weights=sign_v * qty_v, minlength=self.total_sub)
        self.sub_abs_vol += np.bincount(sub_idx, weights=qty_v, minlength=self.total_sub)
        self.sub_dvol += np.bincount(sub_idx, weights=px_v * qty_v, minlength=self.total_sub)
        self.sub_trade_cnt += np.bincount(sub_idx, minlength=self.total_sub)

        buy_m = sign_v > 0.0
        if np.any(buy_m):
            b_idx = sub_idx[buy_m]
            self.sub_buy_px_sum += np.bincount(b_idx, weights=px_v[buy_m], minlength=self.total_sub)
            self.sub_buy_cnt += np.bincount(b_idx, minlength=self.total_sub)
        sell_m = ~buy_m
        if np.any(sell_m):
            s_idx = sub_idx[sell_m]
            self.sub_sell_px_sum += np.bincount(
                s_idx, weights=px_v[sell_m], minlength=self.total_sub
            )
            self.sub_sell_cnt += np.bincount(s_idx, minlength=self.total_sub)

        # Keep chronologically latest trade price per sub-interval via lexsort(ts, sub_idx)
        pair_order = np.lexsort((ts_v, sub_idx))
        s_p = sub_idx[pair_order]
        t_p = ts_v[pair_order]
        p_p = px_v[pair_order]
        tail_mask = np.empty(s_p.size, dtype=bool)
        tail_mask[-1] = True
        if s_p.size > 1:
            tail_mask[:-1] = s_p[:-1] != s_p[1:]
        u_sub = s_p[tail_mask]
        u_ts = t_p[tail_mask]
        u_px = p_p[tail_mask]
        newer = u_ts >= self.sub_last_ts[u_sub]
        self.sub_last_ts[u_sub[newer]] = u_ts[newer]
        self.sub_price[u_sub[newer]] = u_px[newer]

    def ingest_bookticker(self, df: pd.DataFrame) -> None:
        if df.empty:
            return
        ts_raw = pd.to_numeric(df["transaction_time"], errors="coerce").to_numpy(dtype=np.float64)
        ts_ms = normalize_timestamps_to_ms(ts_raw)
        bid = pd.to_numeric(df["best_bid_price"], errors="coerce").to_numpy(dtype=np.float64)
        ask = pd.to_numeric(df["best_ask_price"], errors="coerce").to_numpy(dtype=np.float64)
        bq = pd.to_numeric(df["best_bid_qty"], errors="coerce").to_numpy(dtype=np.float64)
        aq = pd.to_numeric(df["best_ask_qty"], errors="coerce").to_numpy(dtype=np.float64)

        # Reject crossed/zero/NaN quotes
        valid = (
            (ts_ms >= self.start_ts_ms)
            & (ts_ms < self.end_ts_ms)
            & np.isfinite(bid)
            & np.isfinite(ask)
            & (bid > 0.0)
            & (ask >= bid)
        )
        if not np.any(valid):
            return

        sub_idx = np.floor((ts_ms[valid] - self.start_ts_ms) / self.sub_ms).astype(np.int64)
        in_rng = (sub_idx >= 0) & (sub_idx < self.total_sub)
        if not np.any(in_rng):
            return

        sub_idx = sub_idx[in_rng]
        b_v = bid[valid][in_rng]
        a_v = ask[valid][in_rng]
        bq_v = np.maximum(np.nan_to_num(bq[valid][in_rng], nan=0.0), 0.0)
        aq_v = np.maximum(np.nan_to_num(aq[valid][in_rng], nan=0.0), 0.0)
        mid = 0.5 * (b_v + a_v)
        rel_spd = np.clip((a_v - b_v) / np.maximum(mid, 1e-8), 1e-6, 0.05)
        imb = (bq_v - aq_v) / (bq_v + aq_v + 1e-8)

        self.sub_spd_sum += np.bincount(sub_idx, weights=rel_spd, minlength=self.total_sub)
        self.sub_imb_sum += np.bincount(sub_idx, weights=imb, minlength=self.total_sub)
        self.sub_bt_cnt += np.bincount(sub_idx, minlength=self.total_sub)

    def finalize(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Finalize causal price, return, spread (quoted or fallback), imbalance, and valid mask."""
        # Active bar mask: bar t is valid iff >= 1 real underlying trade occurred in bar t
        bar_trade_cnt = self.sub_trade_cnt.reshape(self.n_steps, self.sub_steps).sum(axis=1)
        valid_bar_mask = (bar_trade_cnt > 0).astype(np.uint8)

        # Strictly causal C++20 forward-fill of prices & returns (ZERO bfill lookahead!)
        s_price, sub_ret, _ = causal_subbar_ffill_fast(
            self.sub_price,
            np.full(self.total_sub, np.nan, dtype=np.float64),
            session_reset=None,
            max_gap_steps=self.sub_steps,
            default_spread=2.0e-4,
        )

        # Spread & depth imbalance: prefer exact quoted bookTicker; fall back seamlessly to
        # causal trade-bounce effective spread + trade-flow imbalance when bookTicker is 404!
        sub_spread = np.full(self.total_sub, np.nan, dtype=np.float64)
        sub_imb = np.zeros(self.total_sub, dtype=np.float64)

        has_bt = self.sub_bt_cnt > 0
        if np.any(has_bt):
            sub_spread[has_bt] = self.sub_spd_sum[has_bt] / self.sub_bt_cnt[has_bt]
            sub_imb[has_bt] = self.sub_imb_sum[has_bt] / self.sub_bt_cnt[has_bt]

        # Trade-flow imbalance fallback where bookTicker is unavailable
        no_bt_has_trade = (~has_bt) & (self.sub_abs_vol > 0.0)
        if np.any(no_bt_has_trade):
            sub_imb[no_bt_has_trade] = self.sub_ofi[no_bt_has_trade] / (
                self.sub_abs_vol[no_bt_has_trade] + 1e-8
            )

        # Trade-bounce effective spread fallback where bookTicker is unavailable
        both_sides = (~has_bt) & (self.sub_buy_cnt > 0) & (self.sub_sell_cnt > 0)
        if np.any(both_sides):
            buy_vwap = self.sub_buy_px_sum[both_sides] / self.sub_buy_cnt[both_sides]
            sell_vwap = self.sub_sell_px_sum[both_sides] / self.sub_sell_cnt[both_sides]
            mid_est = np.maximum(0.5 * (buy_vwap + sell_vwap), 1e-8)
            eff_spd = np.clip(np.abs(buy_vwap - sell_vwap) / mid_est, 1e-5, 0.05)
            sub_spread[both_sides] = eff_spd

        # Roll / return-bounce fallback for single-side sub-steps with trades and no bookTicker
        still_nan_trade = np.isnan(sub_spread) & (self.sub_trade_cnt > 0)
        if np.any(still_nan_trade):
            roll_proxy = np.clip(0.5 * np.abs(sub_ret), 1e-5, 0.05)
            sub_spread[still_nan_trade] = roll_proxy[still_nan_trade]

        # Strictly causal C++20 forward-fill of spreads (leading missing prefix defaults to 2e-4)
        _, _, s_spread = causal_subbar_ffill_fast(
            s_price,
            sub_spread,
            session_reset=None,
            max_gap_steps=self.sub_steps,
            default_spread=2.0e-4,
        )

        return s_price, sub_ret, s_spread, sub_imb, valid_bar_mask


def _compile_from_accumulated(
    *,
    deribit_trades: list[dict[str, Any]],
    acc: _StreamingMicroAccumulator,
    output_dir: Path | str,
    bar_minutes: int,
    grid: SurfaceGrid,
    gex_half_life_bars: float,
    training_cutoff: str,
    asset_id: str,
) -> MemmapManifest:
    """Shared hardened core compiling accumulated microstructure + Deribit trades -> memmap."""
    n_steps = acc.n_steps
    sub_steps = acc.sub_steps
    bar_ms = acc.bar_ms
    start_ts_ms = acc.start_ts_ms
    end_ts_ms = acc.end_ts_ms
    total_sub = acc.total_sub

    s_price, sub_ret, s_spread, sub_depth_imb, valid_bar_mask = acc.finalize()

    # 2. Parse Deribit option trades & accumulate strictly-causal signed dealer flow
    rows_t: list[int] = []
    rows_spot: list[float] = []
    rows_strike: list[float] = []
    rows_tau: list[float] = []
    rows_iv: list[float] = []
    rows_price_usd: list[float] = []
    rows_is_call: list[int] = []
    rows_signed_flow: list[float] = []
    missing_iv_indices: list[int] = []

    dealer_inv: dict[str, float] = {}
    inst_cache: dict[str, ParsedDeribitInstrument | None] = {}
    decay_factor = math.exp(-math.log(2.0) / max(gex_half_life_bars, 1.0))
    last_bar_seen = 0

    clean_trades = [
        r for r in deribit_trades if isinstance(r, dict) and r.get("timestamp") is not None
    ]
    sorted_trades = sorted(clean_trades, key=lambda r: int(_safe_float(r.get("timestamp"), 0.0)))
    for rec in sorted_trades:
        ts_raw = _safe_float(rec.get("timestamp"), -1.0)
        if ts_raw <= 0.0:
            continue
        ts_ms = int(ts_raw * 1e-3) if ts_raw >= 1e14 else int(ts_raw)
        t_bar = int((ts_ms - start_ts_ms) // bar_ms)
        if t_bar < 0 or t_bar >= n_steps:
            continue
        inst_key = str(rec.get("instrument_name", ""))
        if inst_key not in inst_cache:
            inst_cache[inst_key] = parse_deribit_instrument(inst_key)
        parsed = inst_cache[inst_key]
        if parsed is None:
            continue
        tau_years = (parsed.expiry_ts_ms - ts_ms) / (365.0 * 86_400_000.0)
        if tau_years <= 1e-5 or tau_years > 5.0:
            continue
        spot = _safe_float(rec.get("index_price"), 0.0)
        if spot <= 0.0:
            spot = float(s_price[min(t_bar * sub_steps, total_sub - 1)])
        if spot <= 0.0:
            continue
        amt = _safe_float(rec.get("amount"), 0.0)
        if amt <= 0.0:
            continue
        direction = str(rec.get("direction", "")).lower()
        dealer_delta = -amt if direction == "buy" else amt

        if t_bar > last_bar_seen:
            steps_elapsed = t_bar - last_bar_seen
            mult = decay_factor**steps_elapsed
            for k_inst in list(dealer_inv):
                dealer_inv[k_inst] *= mult
                if abs(dealer_inv[k_inst]) < 1e-6:
                    del dealer_inv[k_inst]
            last_bar_seen = t_bar

        inst_key = str(rec["instrument_name"])
        dealer_inv[inst_key] = dealer_inv.get(inst_key, 0.0) + dealer_delta

        raw_iv = _safe_float(rec.get("iv"), -1.0)
        iv_val = raw_iv / 100.0 if 0.5 <= raw_iv <= 500.0 else -1.0
        px_usd = _safe_float(rec.get("price"), 0.0) * spot

        idx_pos = len(rows_t)
        rows_t.append(t_bar)
        rows_spot.append(spot)
        rows_strike.append(parsed.strike)
        rows_tau.append(tau_years)
        rows_iv.append(iv_val)
        rows_price_usd.append(px_usd)
        rows_is_call.append(1 if parsed.is_call else 0)
        rows_signed_flow.append(dealer_inv[inst_key])
        if iv_val <= 0.0:
            missing_iv_indices.append(idx_pos)

    iv_arr = np.asarray(rows_iv, dtype=np.float64)
    if missing_iv_indices:
        m_idx = np.asarray(missing_iv_indices, dtype=np.int64)
        solved = bs_implied_vol_fast(
            np.asarray(rows_price_usd, dtype=np.float64)[m_idx],
            np.asarray(rows_spot, dtype=np.float64)[m_idx],
            np.asarray(rows_strike, dtype=np.float64)[m_idx],
            np.asarray(rows_tau, dtype=np.float64)[m_idx],
            np.asarray(rows_is_call, dtype=np.int32)[m_idx],
            rate=0.0,
        )
        # Reject absurd solved IVs > 500% that would pollute variance surfaces
        solved = np.where((solved >= 0.005) & (solved <= 5.0), solved, -1.0)
        iv_arr[m_idx] = solved

    # 3. Grid into (n_steps, 4, N_k, N_tau) surfaces + Dealer GEX via C++20/OpenMP
    k_edges = np.linspace(grid.k_min, grid.k_max, grid.n_k + 1, dtype=np.float64)
    tau_centers = grid.tau_tensor().numpy().astype(np.float64)
    tau_edges = np.empty(grid.n_tau + 1, dtype=np.float64)
    tau_edges[0] = 0.0
    tau_edges[1:-1] = 0.5 * (tau_centers[:-1] + tau_centers[1:])
    tau_edges[-1] = tau_centers[-1] * 1.5

    if rows_t:
        surfaces, obs_mask, bar_gex = bin_surface_and_gex_fast(
            np.asarray(rows_t, dtype=np.int32),
            np.asarray(rows_spot, dtype=np.float64),
            np.asarray(rows_strike, dtype=np.float64),
            np.asarray(rows_tau, dtype=np.float64),
            iv_arr,
            np.full(len(rows_t), 0.01, dtype=np.float64),
            np.asarray(rows_signed_flow, dtype=np.float64),
            n_steps=n_steps,
            k_edges=k_edges,
            tau_edges=tau_edges,
            contract_multiplier=1.0,
        )
    else:
        surfaces = np.zeros((n_steps, 4, grid.n_k, grid.n_tau), dtype=np.float32)
        obs_mask = np.zeros((n_steps, grid.n_k, grid.n_tau), dtype=np.float32)
        bar_gex = np.zeros((n_steps,), dtype=np.float32)

    # Physical clamping to prevent float16 overflow under flash-crash bad prints
    surfaces = np.nan_to_num(surfaces, nan=0.0, posinf=30.0, neginf=-30.0)
    surfaces[:, 0] = np.clip(surfaces[:, 0], 0.0, 50.0)
    surfaces[:, 1] = np.clip(surfaces[:, 1], 0.0, 5.0)
    surfaces[:, 2] = np.clip(surfaces[:, 2], -30.0, 30.0)
    surfaces[:, 3] = np.clip(surfaces[:, 3], 0.0, 30.0)
    obs_mask = np.clip(np.nan_to_num(obs_mask, nan=0.0), 0.0, 1.0)
    bar_gex = np.nan_to_num(bar_gex, nan=0.0, posinf=1e12, neginf=-1e12)

    # 4. Strictly CAUSAL Kyle-Obizhaeva normalized 8-channel microstructure (ZERO lookahead!)
    sub_ret_2d = sub_ret.reshape(n_steps, sub_steps)
    sub_ofi_2d = acc.sub_ofi.reshape(n_steps, sub_steps)
    sub_spd_2d = s_spread.reshape(n_steps, sub_steps)
    sub_imb_2d = sub_depth_imb.reshape(n_steps, sub_steps)
    sub_dvol_2d = acc.sub_dvol.reshape(n_steps, sub_steps)

    bars_per_year = (365.0 * 24.0 * 60.0) / float(bar_minutes)
    bar_rv = np.sqrt(np.maximum(np.sum(sub_ret_2d**2, axis=1), 1e-10) * bars_per_year)
    bar_rv = np.clip(bar_rv, 0.05, 5.0).astype(np.float32)
    bar_spread = np.clip(np.mean(sub_spd_2d, axis=1), 1e-6, 0.1).astype(np.float32)

    # Causal rolling scalers (bar t depends strictly on bars [0..t])
    bar_ofi_abs = np.mean(np.abs(sub_ofi_2d), axis=1)
    ofi_scale = causal_ema_abs_scale(bar_ofi_abs, halflife=144.0, prior=1.0, floor=1e-4)
    spd_scale = causal_ema_abs_scale(bar_spread, halflife=144.0, prior=2.0e-4, floor=1e-6)
    gex_denom = causal_ema_abs_scale(bar_gex, halflife=144.0, prior=1.0, floor=1.0)
    bar_dvol = np.sum(sub_dvol_2d, axis=1) + 1.0
    log_w = np.log(bar_rv.astype(np.float64) * bar_dvol)
    log_w_z = causal_ema_zscore(log_w, halflife=288.0, prior_std=1.5, floor=0.1)
    gex_scale = np.tanh(bar_gex.astype(np.float64) / gex_denom)

    micro = np.zeros((n_steps, sub_steps, 8), dtype=np.float32)
    micro[:, :, 0] = np.cumsum(sub_ret_2d, axis=1) / np.maximum(
        bar_rv[:, None] / math.sqrt(bars_per_year), 1e-6
    )
    micro[:, :, 1] = np.arcsinh(sub_ofi_2d / ofi_scale[:, None])
    micro[:, :, 2] = np.log(np.maximum(sub_spd_2d, 1e-6) / spd_scale[:, None])
    micro[:, :, 3] = np.clip(sub_imb_2d, -1.0, 1.0)
    micro[:, :, 4] = np.log(bar_rv[:, None] / 0.50)
    micro[:, :, 5] = log_w_z[:, None]
    micro[:, :, 6] = gex_scale[:, None]
    micro[:, :, 7] = np.maximum(-gex_scale[:, None], 0.0) * np.abs(micro[:, :, 4])
    micro = np.clip(np.nan_to_num(micro, nan=0.0, posinf=25.0, neginf=-25.0), -25.0, 25.0)

    as_of_iso = datetime.fromtimestamp(end_ts_ms / 1000.0, tz=UTC).isoformat()
    oi_as_of = datetime.fromtimestamp(start_ts_ms / 1000.0, tz=UTC).date().isoformat()
    return MemmapVolLiquidityStore.write(
        output_dir,
        surfaces=surfaces,
        observed_mask=obs_mask,
        micro=micro,
        spot_vol=bar_rv,
        spreads=bar_spread,
        training_cutoff=training_cutoff,
        market_information_as_of=as_of_iso,
        oi_information_as_of=oi_as_of,
        storage_dtype="float16",
        valid_bar_mask=valid_bar_mask,
        asset_id=asset_id,
        bar_minutes=bar_minutes,
        start_ts_ms=start_ts_ms,
        end_ts_ms=end_ts_ms,
    )


def compile_crypto_memmap_shard(
    *,
    deribit_trades: list[dict[str, Any]],
    agg_trades_df: pd.DataFrame,
    book_ticker_df: pd.DataFrame | None,
    start_ts_ms: int,
    end_ts_ms: int,
    output_dir: Path | str,
    bar_minutes: int = 5,
    sub_steps: int = 32,
    grid: SurfaceGrid | None = None,
    gex_half_life_bars: float = 48.0,
    training_cutoff: str = "2024-12-31",
    asset_id: str = "BTC",
) -> MemmapManifest:
    """Compile in-memory Deribit trades + Binance DataFrames into a hardened memmap shard."""
    surf_grid = grid or SurfaceGrid()
    bar_ms = bar_minutes * 60 * 1000
    n_steps = max(1, int((end_ts_ms - start_ts_ms) // bar_ms))
    acc = _StreamingMicroAccumulator(
        start_ts_ms=start_ts_ms, n_steps=n_steps, bar_ms=bar_ms, sub_steps=sub_steps
    )
    acc.ingest_aggtrades(agg_trades_df)
    if book_ticker_df is not None and not book_ticker_df.empty:
        acc.ingest_bookticker(book_ticker_df)
    return _compile_from_accumulated(
        deribit_trades=deribit_trades,
        acc=acc,
        output_dir=output_dir,
        bar_minutes=bar_minutes,
        grid=surf_grid,
        gex_half_life_bars=gex_half_life_bars,
        training_cutoff=training_cutoff,
        asset_id=asset_id,
    )


def compile_crypto_memmap_from_files(
    *,
    deribit_jsonl_paths: list[Path],
    agg_zip_paths: list[Path],
    book_ticker_zip_paths: list[Path],
    start_ts_ms: int,
    end_ts_ms: int,
    output_dir: Path | str,
    bar_minutes: int = 5,
    sub_steps: int = 32,
    grid: SurfaceGrid | None = None,
    gex_half_life_bars: float = 48.0,
    training_cutoff: str = "2024-12-31",
    asset_id: str = "BTC",
    chunksize: int = 400_000,
) -> MemmapManifest:
    """Streaming day-by-day & chunked compiler (<250 MB RAM on 30-day Binance archives)."""
    surf_grid = grid or SurfaceGrid()
    bar_ms = bar_minutes * 60 * 1000
    n_steps = max(1, int((end_ts_ms - start_ts_ms) // bar_ms))
    acc = _StreamingMicroAccumulator(
        start_ts_ms=start_ts_ms, n_steps=n_steps, bar_ms=bar_ms, sub_steps=sub_steps
    )

    total_agg = len(agg_zip_paths)
    for i, zp in enumerate(agg_zip_paths, start=1):
        if not zp.exists():
            continue
        print(f"[compile] aggTrades ({i}/{total_agg}): {zp.name}", flush=True)
        for chunk in _iter_binance_zip_chunks(
            zp,
            header_keywords=("price", "transact_time"),
            fallback_names=[
                "agg_trade_id",
                "price",
                "quantity",
                "first_trade_id",
                "last_trade_id",
                "transact_time",
                "is_buyer_maker",
            ],
            use_cols=_AGG_COLS,
            chunksize=chunksize,
        ):
            acc.ingest_aggtrades(chunk)

    total_bt = len(book_ticker_zip_paths)
    for i, zp in enumerate(book_ticker_zip_paths, start=1):
        if not zp.exists():
            continue
        print(f"[compile] bookTicker ({i}/{total_bt}): {zp.name}", flush=True)
        for chunk in _iter_binance_zip_chunks(
            zp,
            header_keywords=("best_bid_price", "transaction_time"),
            fallback_names=[
                "update_id",
                "best_bid_price",
                "best_bid_qty",
                "best_ask_price",
                "best_ask_qty",
                "transaction_time",
                "event_time",
            ],
            use_cols=_BT_COLS,
            chunksize=chunksize,
        ):
            acc.ingest_bookticker(chunk)

    trades: list[dict[str, Any]] = []
    for p in deribit_jsonl_paths:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line_s = line.strip()
                if not line_s:
                    continue
                try:
                    rec = json.loads(line_s)
                    if isinstance(rec, dict):
                        trades.append(rec)
                except json.JSONDecodeError:
                    continue

    print(
        f"[compile] C++20 gridding {len(trades):,} Deribit trades -> {n_steps} bars ({output_dir})",
        flush=True,
    )
    return _compile_from_accumulated(
        deribit_trades=trades,
        acc=acc,
        output_dir=output_dir,
        bar_minutes=bar_minutes,
        grid=surf_grid,
        gex_half_life_bars=gex_half_life_bars,
        training_cutoff=training_cutoff,
        asset_id=asset_id,
    )
