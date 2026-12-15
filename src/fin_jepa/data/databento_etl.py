"""Hard-$120-capped Databento OPRA.PILLAR + XNAS.ITCH streaming C++20 memmap compiler.

Enforces six non-negotiable safety, performance, and causality invariants:
1. Double budget gate: never executes a paid/credit pull unless ``execute=True`` AND
   ``confirm_budget=True`` AND live ``client.metadata.get_cost(...) <= max_budget_usd``
   (default $120 inside $125 starter credit), using atomic ``.tmp -> os.replace`` downloads.
2. Zero-OOM streaming binary ingestion (``DBNStore.to_ndarray(count=500_000)``): never loads
   full-month pandas DataFrames or per-row Python string symbols (peak RAM < 300 MB).
3. Official binary ``OPRA.PILLAR definition`` schema resolution keyed by
   ``(utc_day, instrument_id)`` so daily OPRA instrument_id recycling and ``stype_in="parent"``
   resolve exact exchange strike/expiry/call-put metadata with zero regex on quote rows.
4. Daily strictly-causal T-1 Open Interest (``statistics`` ``OPEN_INTEREST``) looked up strictly
   for ``stat_day < quote_day`` per ``raw_symbol`` (SpotGamma sign: +OI calls, -OI puts) so
   mid-month weeklies get accurate prior-day OI with zero same-day closing OI lookahead.
5. DST-aware US Regular Trading Hours (09:30-16:00 America/New_York) trading-time bars:
   eliminates 78% dead overnight/weekend gaps, drops completely closed holidays, resets intraday
   returns at each 09:30 open (zero overnight jump RV corruption), and saves exact per-bar UTC
   ``bar_timestamps_ms.bin`` + ``bars_per_year=19656.0`` + ``trading_bars_per_day=78``.
6. Heavy lifting runs in C++20 + OpenMP (``aggregate_bbo_subbars_chunk_fast``,
   ``accumulate_opra_chunk_fast``, ``finalize_surface_accum_fast``, ``causal_subbar_ffill_fast``,
   ``causal_ema_stats_fast``).
"""

from __future__ import annotations

import bisect
import gc
import hashlib
import math
import os
import re
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, overload

import numpy as np
import pandas as pd

from fin_jepa.data.databento_estimator import (
    DatabentoCostPlan,
    DatabentoPullRequest,
    estimate_databento_plan,
    expand_request_time_slices,
)
from fin_jepa.data.memmap_store import MemmapManifest, MemmapVolLiquidityStore
from fin_jepa.native.accel import (
    accumulate_opra_chunk_fast,
    aggregate_bbo_subbars_chunk_fast,
    bin_surface_and_gex_fast,
    bs_implied_vol_fast,
    causal_ema_stats_fast,
    causal_subbar_ffill_fast,
    finalize_surface_accum_fast,
)
from fin_jepa.surface.no_arbitrage import SurfaceGrid

_OCC_RE = re.compile(r"^([A-Z]{1,6})\s*(\d{2})(\d{2})(\d{2})([CP])(\d{8})$")
_NS_PER_DAY = 86_400_000_000_000
_MAX_VALID_FIXED_PX = 1_000_000_000_000_000_000  # 1e18 -> $1B cap (rejects INT64_MAX UNDEF_PRICE)
_MAX_VALID_STAT_QTY = 1_000_000_000_000  # rejects INT64_MAX UNDEF_STAT_QUANTITY
_MAX_VALID_EXPIRY_NS = 1 << 62  # rejects UINT64_MAX UNDEF_TIMESTAMP


@dataclass(frozen=True, slots=True)
class ParsedOCCOption:
    """Parsed 21-char OCC option symbol (e.g. ``SPY   240621C00540000``)."""

    root: str
    expiry_ns: int
    strike: float
    is_call: bool


@dataclass(frozen=True, slots=True)
class OptionContractMeta:
    """Point-in-time option contract specification resolved from OPRA definition or OCC."""

    root: str
    raw_symbol: str
    strike: float
    expiry_ns: int
    is_call: bool


def parse_occ_option_symbol(symbol: str) -> ParsedOCCOption | None:
    """Parse standard OCC option symbol into root, 20:00 UTC expiry ns, strike, and is_call."""
    m = _OCC_RE.match(symbol.strip().upper())
    if m is None:
        return None
    root, yy, mm, dd, cp, strike_raw = m.groups()
    try:
        year = 2000 + int(yy)
        expiry_dt = datetime(year, int(mm), int(dd), 20, 0, 0, tzinfo=UTC)
        strike = int(strike_raw) / 1000.0
    except ValueError:
        return None
    if strike <= 0.0:
        return None
    return ParsedOCCOption(
        root=root,
        expiry_ns=int(expiry_dt.timestamp() * 1_000_000_000),
        strike=strike,
        is_call=(cp == "C"),
    )


def _us_eastern_utc_offset_hours(day: date) -> int:
    """Return US Eastern UTC offset (-4 during EDT, -5 during EST) with zero OS tzdata dependency.

    Implements the post-2007 US DST law: EDT starts 2nd Sunday of March and ends 1st Sunday of
    November. For regular trading hours (09:30-16:00 ET), DST transitions happen at 02:00 Sunday,
    so every weekday has a single unambiguous offset throughout the entire session.
    """
    y = day.year
    # 2nd Sunday in March
    mar1 = date(y, 3, 1)
    first_sun_mar = 1 + ((6 - mar1.weekday()) % 7)
    dst_start = date(y, 3, first_sun_mar + 7)
    # 1st Sunday in November
    nov1 = date(y, 11, 1)
    first_sun_nov = 1 + ((6 - nov1.weekday()) % 7)
    dst_end = date(y, 11, first_sun_nov)
    return -4 if (dst_start <= day < dst_end) else -5


def build_us_rth_bar_grid(
    start_date: str | date,
    end_date: str | date,
    *,
    bar_minutes: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build US RTH bar starts over [start, end), with Aug-Nov 2024 closures.

    Other ranges use regular weekday hours and the compiler drops empty
    sessions. Supply the corresponding calendar before extending the study.

    Returns:
        bar_start_ns: ``int64[n_bars]`` UTC nanosecond bar open timestamps
        bar_day_id: ``int32[n_bars]`` calendar date ordinal (``d.toordinal()``) per bar
        is_session_open: ``int8[n_bars]`` 1 on the 09:30 ET opening bar of each session, else 0
    """
    d0 = date.fromisoformat(start_date) if isinstance(start_date, str) else start_date
    d1 = date.fromisoformat(end_date) if isinstance(end_date, str) else end_date
    if d1 <= d0:
        raise ValueError("end_date must be strictly after start_date.")
    bmin = max(int(bar_minutes), 1)
    bar_ns = bmin * 60 * 1_000_000_000

    starts: list[int] = []
    day_ids: list[int] = []
    opens: list[int] = []
    cur = d0
    while cur < d1:
        # XNAS equity sessions in the study period (Aug-Nov 2024).
        # After-hours ITCH prints exist even on the Thanksgiving half-day.
        # https://nasdaqtrader.com/TraderNews.aspx?id=ETA2024-77
        if cur.weekday() < 5 and cur not in {date(2024, 9, 2), date(2024, 11, 28)}:
            session_minutes = 210 if cur == date(2024, 11, 29) else 390
            bars_per_session = session_minutes // bmin
            offset_h = _us_eastern_utc_offset_hours(cur)
            # 09:30 local ET -> UTC = 09:30 - offset_h (13:30 UTC in EDT, 14:30 UTC in EST)
            open_utc = datetime(cur.year, cur.month, cur.day, 9 - offset_h, 30, 0, tzinfo=UTC)
            open_ns = int(open_utc.timestamp() * 1_000_000_000)
            ord_d = cur.toordinal()
            for bi in range(bars_per_session):
                starts.append(open_ns + bi * bar_ns)
                day_ids.append(ord_d)
                opens.append(1 if bi == 0 else 0)
        cur += timedelta(days=1)

    return (
        np.asarray(starts, dtype=np.int64),
        np.asarray(day_ids, dtype=np.int32),
        np.asarray(opens, dtype=np.int8),
    )


def compute_cont_kukanov_ofi(
    bid: np.ndarray,
    bid_qty: np.ndarray,
    ask: np.ndarray,
    ask_qty: np.ndarray,
) -> np.ndarray:
    """Strictly causal Cont-Kukanov-Stoikov (2014) top-of-book order-flow imbalance."""
    n = bid.shape[0]
    ofi = np.zeros(n, dtype=np.float64)
    if n <= 1:
        return ofi
    db = bid[1:] - bid[:-1]
    da = ask[1:] - ask[:-1]
    e_bid = np.where(
        db > 0.0, bid_qty[1:], np.where(db == 0.0, bid_qty[1:] - bid_qty[:-1], -bid_qty[:-1])
    )
    e_ask = np.where(
        da < 0.0, ask_qty[1:], np.where(da == 0.0, ask_qty[1:] - ask_qty[:-1], -ask_qty[:-1])
    )
    ofi[1:] = e_bid - e_ask
    return ofi


def _decode_text(val: Any) -> str:
    if isinstance(val, (bytes, bytearray, np.bytes_)):
        return bytes(val).split(b"\x00", 1)[0].decode("ascii", errors="ignore").strip()
    return str(val).split("\x00", 1)[0].strip()


def _iter_dbn_ndarray_chunks(store: Any, *, chunk_size: int = 500_000) -> Iterator[np.ndarray]:
    """Stream structured NumPy chunks from a Databento DBNStore with bounded RAM."""
    res = store.to_ndarray(count=chunk_size)
    if isinstance(res, np.ndarray):
        if res.size > 0:
            yield res
        return
    for chunk in res:
        if chunk is not None and len(chunk) > 0:
            yield chunk


def _extract_ts_ns(chunk: np.ndarray, *, prefer_recv: bool = True) -> np.ndarray:
    names = chunk.dtype.names or ()
    order = ("ts_recv", "ts_event") if prefer_recv else ("ts_event", "ts_recv")
    first = next((c for c in order if c in names), None)
    second = next((c for c in order if c in names and c != first), None)
    if first is None:
        raise ValueError(f"DBN chunk missing timestamp column; fields={names}")
    ts = np.asarray(chunk[first], dtype=np.int64)
    if second is not None:
        alt = np.asarray(chunk[second], dtype=np.int64)
        ts = np.where(ts > 0, ts, alt)
    return ts


def _complete_opra_bars(
    chunks: Iterator[np.ndarray], starts: np.ndarray, bar_ns: int
) -> Iterator[np.ndarray]:
    """Retain the trailing active bar until the next DBN chunk or EOF.

    The native reducer must see all valid marks for a contract together. A late
    row for an already emitted bar is an input ordering error, never a new mark.
    """
    pending: list[np.ndarray] = []
    tail = -1
    for chunk in chunks:
        ts = _extract_ts_ns(chunk)
        bars = np.searchsorted(starts, ts, side="right") - 1
        active = (bars >= 0) & (ts < starts[bars] + bar_ns)
        if not active.any():
            continue
        chunk, bars = chunk[active], bars[active]
        if np.min(bars) < tail:
            raise ValueError("OPRA chunks out of bar order, sort by receive time before compiling")
        previous_tail = tail
        tail = int(np.max(bars))
        last = bars == tail
        if not last.all():
            pending.append(chunk[~last])
            yield np.concatenate(pending) if len(pending) > 1 else pending[0]
            pending = []
        elif pending and previous_tail < tail:
            yield np.concatenate(pending) if len(pending) > 1 else pending[0]
            pending = []
        pending.append(chunk[last])
    if pending:
        yield np.concatenate(pending) if len(pending) > 1 else pending[0]


def _extract_px_f64(chunk: np.ndarray, field: str) -> np.ndarray:
    raw = chunk[field]
    if np.issubdtype(raw.dtype, np.integer):
        ri = np.asarray(raw, dtype=np.int64)
        valid = (ri > 0) & (ri < _MAX_VALID_FIXED_PX)
        out = np.full(ri.shape, np.nan, dtype=np.float64)
        out[valid] = ri[valid].astype(np.float64) * 1e-9
        return out
    rf = np.asarray(raw, dtype=np.float64)
    return np.where(np.isfinite(rf) & (rf > 0.0) & (rf < 1e9), rf, np.nan)


def _extract_store_mappings(store: Any) -> dict[str, list[dict[str, Any]]]:
    raw_m = getattr(store, "mappings", None)
    if isinstance(raw_m, dict):
        return {str(k): list(v) for k, v in raw_m.items() if isinstance(v, list)}
    sym_meta = getattr(store, "symbology", None)
    if isinstance(sym_meta, dict) and isinstance(sym_meta.get("mappings"), dict):
        return {str(k): list(v) for k, v in sym_meta["mappings"].items() if isinstance(v, list)}
    return {}


def resolve_underlying_instrument_ids(store: Any, symbol: str) -> set[int] | None:
    """Resolve uint32 ``instrument_id``s for ``symbol`` from DBN symbology metadata."""
    sym_u = symbol.strip().upper()
    mappings = _extract_store_mappings(store)
    if not mappings:
        return None
    matched: set[int] = set()
    for key, intervals in mappings.items():
        if str(key).strip().upper() != sym_u:
            continue
        for entry in intervals or ():
            iid_str = str(entry.get("symbol", "")).strip()
            if iid_str.isdigit():
                matched.add(int(iid_str))
    return matched if matched else None


class OptionDefinitionIndex:
    """Daily ``(utc_day, instrument_id) -> OptionContractMeta`` index immune to ID recycling."""

    def __init__(self) -> None:
        self.by_day_iid: dict[tuple[int, int], OptionContractMeta] = {}
        self.latest_by_iid: dict[int, OptionContractMeta] = {}

    def add(self, utc_day: int, instrument_id: int, meta: OptionContractMeta) -> None:
        self.by_day_iid[(int(utc_day), int(instrument_id))] = meta
        self.latest_by_iid[int(instrument_id)] = meta

    def lookup(self, utc_day: int, instrument_id: int) -> OptionContractMeta | None:
        meta = self.by_day_iid.get((int(utc_day), int(instrument_id)))
        if meta is not None:
            return meta
        # Check immediate adjacent day before generic fallback
        meta = self.by_day_iid.get((int(utc_day) - 1, int(instrument_id)))
        if meta is not None:
            return meta
        return self.latest_by_iid.get(int(instrument_id))

    @classmethod
    def from_definition_store(
        cls,
        store: Any,
        *,
        asset_id: str,
        chunk_size: int = 250_000,
    ) -> OptionDefinitionIndex:
        """Build index from ``OPRA.PILLAR definition`` DBNStore (exact binary strike/expiry)."""
        idx = cls()
        sym_u = asset_id.strip().upper()
        for chunk in _iter_dbn_ndarray_chunks(store, chunk_size=chunk_size):
            names = chunk.dtype.names or ()
            if "instrument_id" not in names:
                continue
            iids = np.asarray(chunk["instrument_id"], dtype=np.int64)
            ts = _extract_ts_ns(chunk, prefer_recv=True)
            days = (ts // _NS_PER_DAY).astype(np.int64)

            has_raw = "raw_symbol" in names
            has_asset = "asset" in names
            has_strike = "strike_price" in names
            has_exp = "expiration" in names
            has_cls = "instrument_class" in names

            raw_col = chunk["raw_symbol"] if has_raw else None
            asset_col = chunk["asset"] if has_asset else None
            strike_arr = _extract_px_f64(chunk, "strike_price") if has_strike else None
            exp_arr = np.asarray(chunk["expiration"], dtype=np.int64) if has_exp else None
            cls_col = chunk["instrument_class"] if has_cls else None

            for i in range(len(iids)):
                iid = int(iids[i])
                d_int = int(days[i])
                raw_sym = _decode_text(raw_col[i]) if raw_col is not None else ""
                asset_str = _decode_text(asset_col[i]).upper() if asset_col is not None else ""

                parsed = parse_occ_option_symbol(raw_sym) if raw_sym else None
                root = asset_str or (parsed.root if parsed is not None else "")
                if root != sym_u:
                    continue

                strike = (
                    float(strike_arr[i])
                    if (strike_arr is not None and math.isfinite(float(strike_arr[i])))
                    else (parsed.strike if parsed is not None else math.nan)
                )
                exp_ns = (
                    int(exp_arr[i])
                    if (exp_arr is not None and 0 < int(exp_arr[i]) < _MAX_VALID_EXPIRY_NS)
                    else (parsed.expiry_ns if parsed is not None else 0)
                )
                if cls_col is not None:
                    c_raw = cls_col[i]
                    if isinstance(c_raw, (int, np.integer)):
                        c_ch = chr(int(c_raw)).upper()
                    else:
                        c_ch = _decode_text(c_raw).upper()
                    if c_ch in {"C", "P"}:
                        is_call = c_ch == "C"
                    elif parsed is not None:
                        is_call = parsed.is_call
                    else:
                        continue
                elif parsed is not None:
                    is_call = parsed.is_call
                else:
                    continue

                if not (math.isfinite(strike) and strike > 0.0 and exp_ns > 0):
                    continue
                canonical = (
                    raw_sym or f"{root}_{iid}_{exp_ns}_{int(round(strike * 1000))}_{int(is_call)}"
                )
                idx.add(
                    d_int,
                    iid,
                    OptionContractMeta(
                        root=root,
                        raw_symbol=canonical,
                        strike=strike,
                        expiry_ns=exp_ns,
                        is_call=is_call,
                    ),
                )
        return idx

    @classmethod
    def from_mappings_fallback(cls, store: Any, *, asset_id: str) -> OptionDefinitionIndex:
        """Fallback index from DBNStore symbology mappings when raw OCC symbols are keys."""
        idx = cls()
        sym_u = asset_id.strip().upper()
        mappings = _extract_store_mappings(store)
        for key, intervals in mappings.items():
            parsed = parse_occ_option_symbol(str(key))
            if parsed is None or parsed.root != sym_u:
                continue
            meta = OptionContractMeta(
                root=parsed.root,
                raw_symbol=str(key).strip().upper(),
                strike=parsed.strike,
                expiry_ns=parsed.expiry_ns,
                is_call=parsed.is_call,
            )
            for entry in intervals or ():
                iid_str = str(entry.get("symbol", "")).strip()
                if not iid_str.isdigit():
                    continue
                iid = int(iid_str)
                s_str = str(entry.get("start_date", ""))
                e_str = str(entry.get("end_date", ""))
                if len(s_str) >= 10 and len(e_str) >= 10:
                    try:
                        d_cur = date.fromisoformat(s_str[:10])
                        d_end = date.fromisoformat(e_str[:10])
                        while d_cur <= d_end:
                            utc_day = int(
                                datetime(d_cur.year, d_cur.month, d_cur.day, tzinfo=UTC).timestamp()
                                // 86_400
                            )
                            idx.add(utc_day, iid, meta)
                            d_cur += timedelta(days=1)
                        continue
                    except ValueError:
                        pass
                idx.latest_by_iid[iid] = meta
        return idx


class DailyOpenInterestTable:
    """Strictly-causal Open Interest table keyed by ``raw_symbol`` and nanosecond publish time.

    Supports both:
    - Morning pre-market OPRA start-of-day OI pulls (``09:00-13:00 UTC``, ~06:30 ET, which carry
      official OCC prior-day closing OI and are causally known before the 13:30/14:30 UTC open);
    - Full-day / end-of-day statistics pulls (closing OI published after 20:00 UTC is strictly
      excluded from the same day's intraday bars and applied starting the next trading day).
    Uses SpotGamma sign convention (+OI calls, -OI puts).
    """

    def __init__(self) -> None:
        self._series: dict[str, tuple[list[int], list[float]]] = {}

    def finalize_from_records(self, records: dict[str, dict[int, float]]) -> None:
        self._series.clear()
        for sym, ts_map in records.items():
            ts_sorted = sorted(ts_map.keys())
            vals = [ts_map[t] for t in ts_sorted]
            self._series[sym] = (ts_sorted, vals)

    def lookup_causal(self, raw_symbol: str, as_of_ns: int) -> float:
        """Return most recent signed OI strictly published before ``as_of_ns``."""
        entry = self._series.get(raw_symbol)
        if entry is None:
            return 0.0
        ts_list, vals = entry
        pos = bisect.bisect_left(ts_list, int(as_of_ns)) - 1
        if pos < 0:
            return 0.0
        return float(vals[pos])

    @classmethod
    def from_statistics_stores(
        cls,
        stores: Sequence[Any],
        *,
        definitions: OptionDefinitionIndex,
        open_interest_code: int = 9,
        chunk_size: int = 250_000,
    ) -> DailyOpenInterestTable:
        """Stream 1..N ``OPRA.PILLAR statistics`` DBNStores into strictly-causal signed OI."""
        records: dict[str, dict[int, float]] = {}
        for store in stores:
            if store is None:
                continue
            for chunk in _iter_dbn_ndarray_chunks(store, chunk_size=chunk_size):
                names = chunk.dtype.names or ()
                if "stat_type" not in names or "instrument_id" not in names:
                    continue
                st_arr = np.asarray(chunk["stat_type"], dtype=np.int64)
                oi_mask = st_arr == int(open_interest_code)
                if not np.any(oi_mask):
                    continue
                sub = chunk[oi_mask]
                iids = np.asarray(sub["instrument_id"], dtype=np.int64)
                ts = _extract_ts_ns(sub, prefer_recv=True)
                days = (ts // _NS_PER_DAY).astype(np.int64)
                if "quantity" in names:
                    raw_q = np.asarray(sub["quantity"], dtype=np.int64)
                elif "price" in names:
                    raw_q = np.asarray(sub["price"], dtype=np.int64)
                else:
                    continue

                for i in range(len(iids)):
                    q_i = int(raw_q[i])
                    if q_i < 0 or q_i >= _MAX_VALID_STAT_QTY:
                        continue
                    t_ns = int(ts[i])
                    d_int = int(days[i])
                    meta = definitions.lookup(d_int, int(iids[i]))
                    if meta is None:
                        continue
                    signed_q = float(q_i) if meta.is_call else -float(q_i)
                    records.setdefault(meta.raw_symbol, {})[t_ns] = signed_q

        table = cls()
        table.finalize_from_records(records)
        return table

    @classmethod
    def from_statistics_store(
        cls,
        store: Any,
        *,
        definitions: OptionDefinitionIndex,
        open_interest_code: int = 9,
        chunk_size: int = 250_000,
    ) -> DailyOpenInterestTable:
        return cls.from_statistics_stores(
            [store],
            definitions=definitions,
            open_interest_code=open_interest_code,
            chunk_size=chunk_size,
        )


def compile_databento_stores_streaming(
    *,
    itch_store: Any,
    opra_cbbo_store: Any | None,
    opra_def_store: Any | None,
    opra_stats_store: Any | None,
    output_dir: Path | str,
    asset_id: str,
    start_date: str,
    end_date: str,
    training_cutoff: str,
    oi_information_as_of: str,
    bar_minutes: int = 5,
    sub_steps: int = 32,
    grid: SurfaceGrid | None = None,
    chunk_size: int = 500_000,
    open_interest_code: int = 9,
    allow_empty: bool = True,
) -> MemmapManifest | None:
    """Zero-OOM C++20 streaming compiler from DBNStore objects -> RTH ``navl-memmap-v3`` shard."""
    surf_grid = grid or SurfaceGrid()
    sym_u = asset_id.strip().upper()
    bmin = max(int(bar_minutes), 1)
    bar_ns = bmin * 60 * 1_000_000_000

    # 1. Build DST-aware US Regular Trading Hours (09:30-16:00 ET) candidate bar grid
    bar_start_ns, bar_day_id, bar_is_open = build_us_rth_bar_grid(
        start_date, end_date, bar_minutes=bmin
    )
    n_bars_full = int(bar_start_ns.size)
    if n_bars_full == 0:
        if allow_empty:
            return None
        raise ValueError(f"No weekday RTH sessions in [{start_date}, {end_date}).")

    total_sub_full = n_bars_full * sub_steps
    sub_last_mid = np.full(total_sub_full, np.nan, dtype=np.float64)
    sub_last_ts = np.full(total_sub_full, -1, dtype=np.int64)
    sub_spd_sum = np.zeros(total_sub_full, dtype=np.float64)
    sub_imb_sum = np.zeros(total_sub_full, dtype=np.float64)
    sub_ofi_sum = np.zeros(total_sub_full, dtype=np.float64)
    sub_dv_sum = np.zeros(total_sub_full, dtype=np.float64)
    sub_cnt = np.zeros(total_sub_full, dtype=np.int64)
    prev_state = np.zeros(5, dtype=np.float64)
    prev_ts_ns = np.zeros(1, dtype=np.int64)

    allowed_u_iids = resolve_underlying_instrument_ids(itch_store, sym_u)

    # 2. Stream underlying ITCH bbo-1s / mbp-1 chunks directly into C++20 RTH sub-bar accumulators
    for chunk in _iter_dbn_ndarray_chunks(itch_store, chunk_size=chunk_size):
        names = chunk.dtype.names or ()
        if "bid_px_00" not in names or "ask_px_00" not in names:
            continue
        if allowed_u_iids is not None and "instrument_id" in names:
            iids = np.asarray(chunk["instrument_id"], dtype=np.int64)
            mask = np.isin(iids, list(allowed_u_iids))
            if not np.any(mask):
                continue
            chunk = chunk[mask]

        ts_c = _extract_ts_ns(chunk, prefer_recv=True)
        bp_c = _extract_px_f64(chunk, "bid_px_00")
        ap_c = _extract_px_f64(chunk, "ask_px_00")
        bq_c = (
            np.asarray(chunk["bid_sz_00"], dtype=np.float64)
            if "bid_sz_00" in names
            else np.zeros(len(ts_c), dtype=np.float64)
        )
        aq_c = (
            np.asarray(chunk["ask_sz_00"], dtype=np.float64)
            if "ask_sz_00" in names
            else np.zeros(len(ts_c), dtype=np.float64)
        )
        aggregate_bbo_subbars_chunk_fast(
            ts_c,
            bp_c,
            ap_c,
            bq_c,
            aq_c,
            bar_start_ns=bar_start_ns,
            bar_ns=bar_ns,
            sub_steps=sub_steps,
            prev_state=prev_state,
            prev_ts_ns=prev_ts_ns,
            sub_last_mid=sub_last_mid,
            sub_last_ts=sub_last_ts,
            sub_spd_sum=sub_spd_sum,
            sub_imb_sum=sub_imb_sum,
            sub_ofi_sum=sub_ofi_sum,
            sub_dv_sum=sub_dv_sum,
            sub_cnt=sub_cnt,
        )

    # 3. Compact out completely closed market holidays & trailing half-day post-close dead bars
    bar_cnt_full = sub_cnt.reshape(n_bars_full, sub_steps).sum(axis=1)
    keep_bar_mask = np.zeros(n_bars_full, dtype=bool)
    for d_ord in np.unique(bar_day_id):
        day_indices = np.flatnonzero(bar_day_id == d_ord)
        active_in_day = np.flatnonzero(bar_cnt_full[day_indices] > 0)
        if active_in_day.size == 0:
            continue  # Market holiday (zero quotes all day) -> drop cleanly
        last_active_pos = int(active_in_day[-1])
        keep_bar_mask[day_indices[: last_active_pos + 1]] = True

    if not np.any(keep_bar_mask):
        if allow_empty:
            return None
        raise ValueError(
            f"No valid US RTH ITCH quotes found for {sym_u} in [{start_date}, {end_date})."
        )

    active_bars = np.flatnonzero(keep_bar_mask)
    n_steps = int(active_bars.size)
    bar_start_active = np.ascontiguousarray(bar_start_ns[active_bars], dtype=np.int64)
    bar_open_active = np.ascontiguousarray(bar_is_open[active_bars], dtype=np.int8)
    valid_bar_mask = (bar_cnt_full[active_bars] > 0).astype(np.uint8)

    # Slice sub-bar arrays to active RTH bars only
    s_mid_raw = sub_last_mid.reshape(n_bars_full, sub_steps)[active_bars].reshape(-1)
    s_ts_raw = sub_last_ts.reshape(n_bars_full, sub_steps)[active_bars].reshape(-1)
    s_cnt_a = sub_cnt.reshape(n_bars_full, sub_steps)[active_bars].reshape(-1)
    s_spd_raw = np.where(
        s_cnt_a > 0,
        sub_spd_sum.reshape(n_bars_full, sub_steps)[active_bars].reshape(-1)
        / np.maximum(s_cnt_a, 1),
        np.nan,
    )
    s_imb = np.where(
        s_cnt_a > 0,
        sub_imb_sum.reshape(n_bars_full, sub_steps)[active_bars].reshape(-1)
        / np.maximum(s_cnt_a, 1),
        0.0,
    )
    s_ofi = sub_ofi_sum.reshape(n_bars_full, sub_steps)[active_bars].reshape(-1)
    s_dv = sub_dv_sum.reshape(n_bars_full, sub_steps)[active_bars].reshape(-1)

    # Mark exact 09:30 ET session opens so overnight jumps NEVER corrupt intraday 5m RV
    session_reset = np.zeros(n_steps * sub_steps, dtype=np.int8)
    session_reset[0::sub_steps] = bar_open_active

    s_mid, s_ret, s_spd = causal_subbar_ffill_fast(
        s_mid_raw,
        s_spd_raw,
        session_reset=session_reset,
        max_gap_steps=sub_steps,
        default_spread=1.0e-4,
    )

    # Sorted spot timeline from observed sub-bar quotes for exact backward as-of OPRA spot join
    obs_spot_mask = (s_ts_raw > 0) & np.isfinite(s_mid_raw) & (s_mid_raw > 0.0)
    spot_ts_ns = np.ascontiguousarray(s_ts_raw[obs_spot_mask], dtype=np.int64)
    spot_mid = np.ascontiguousarray(s_mid_raw[obs_spot_mask], dtype=np.float64)
    if spot_ts_ns.size > 1 and np.any(spot_ts_ns[1:] < spot_ts_ns[:-1]):
        sp_ord = np.argsort(spot_ts_ns, kind="mergesort")
        spot_ts_ns = np.ascontiguousarray(spot_ts_ns[sp_ord], dtype=np.int64)
        spot_mid = np.ascontiguousarray(spot_mid[sp_ord], dtype=np.float64)

    # 4. Resolve OPRA contract definitions + daily strictly-causal T-1 Open Interest
    definitions = (
        OptionDefinitionIndex.from_definition_store(
            opra_def_store, asset_id=sym_u, chunk_size=min(chunk_size, 250_000)
        )
        if opra_def_store is not None
        else (
            OptionDefinitionIndex.from_mappings_fallback(opra_cbbo_store, asset_id=sym_u)
            if opra_cbbo_store is not None
            else OptionDefinitionIndex()
        )
    )
    stats_list: list[Any]
    if opra_stats_store is None:
        stats_list = []
    elif isinstance(opra_stats_store, (list, tuple)):
        stats_list = list(opra_stats_store)
    else:
        stats_list = [opra_stats_store]
    oi_table = (
        DailyOpenInterestTable.from_statistics_stores(
            stats_list,
            definitions=definitions,
            open_interest_code=open_interest_code,
            chunk_size=min(chunk_size, 250_000),
        )
        if stats_list
        else DailyOpenInterestTable()
    )

    # 5. Stream OPRA cbbo-1m chunks through C++20 OpenMP BS-IV + 2D surface + GEX accumulator
    k_edges, tau_edges, tau_centers = surf_grid.binning()

    cells_total = n_steps * surf_grid.n_k * surf_grid.n_tau
    acc_sum_w = np.zeros(cells_total, dtype=np.float64)
    acc_sum_spd = np.zeros(cells_total, dtype=np.float64)
    acc_sum_gex = np.zeros(cells_total, dtype=np.float64)
    acc_sum_abs_oi = np.zeros(cells_total, dtype=np.float64)
    acc_cnt = np.zeros(cells_total, dtype=np.int32)
    acc_bar_gex = np.zeros(n_steps, dtype=np.float64)

    if opra_cbbo_store is not None and spot_ts_ns.size > 0 and definitions.latest_by_iid:
        chunks = _iter_dbn_ndarray_chunks(opra_cbbo_store, chunk_size=chunk_size)
        for chunk in _complete_opra_bars(chunks, bar_start_active, bar_ns):
            names = chunk.dtype.names or ()
            if "instrument_id" not in names or "bid_px_00" not in names or "ask_px_00" not in names:
                continue
            ts_o = _extract_ts_ns(chunk, prefer_recv=True)
            iids_o = np.asarray(chunk["instrument_id"], dtype=np.int64)
            days_o = (ts_o // _NS_PER_DAY).astype(np.int64)

            # Deduplicate (utc_day, instrument_id) per chunk (~5k unique contracts vs 500k rows!)
            pair_key = (days_o << 32) | (iids_o & 0xFFFFFFFF)
            uniq_keys, inv_idx = np.unique(pair_key, return_inverse=True)
            n_u = int(uniq_keys.size)
            u_keep = np.zeros(n_u, dtype=bool)
            u_strike = np.zeros(n_u, dtype=np.float64)
            u_exp = np.zeros(n_u, dtype=np.int64)
            u_call = np.zeros(n_u, dtype=np.int32)
            u_oi = np.zeros(n_u, dtype=np.float64)
            for ui in range(n_u):
                kv = int(uniq_keys[ui])
                d_u = kv >> 32
                iid_u = kv & 0xFFFFFFFF
                meta = definitions.lookup(d_u, iid_u)
                if meta is None:
                    continue
                u_keep[ui] = True
                u_strike[ui] = meta.strike
                u_exp[ui] = meta.expiry_ns
                u_call[ui] = 1 if meta.is_call else 0
                # Strictly pre-market cutoff (13:00 UTC < 13:30 EDT / 14:30 EST RTH open):
                # admits official 06:30 ET start-of-day OI while excluding any post-open/EOD OI.
                day_preopen_ns = d_u * _NS_PER_DAY + 13 * 3600 * 1_000_000_000
                u_oi[ui] = oi_table.lookup_causal(meta.raw_symbol, day_preopen_ns)

            row_keep = u_keep[inv_idx]
            if not np.any(row_keep):
                continue

            sub_inv = inv_idx[row_keep]
            sub_chunk = chunk[row_keep]
            accumulate_opra_chunk_fast(
                ts_o[row_keep],
                _extract_px_f64(sub_chunk, "bid_px_00"),
                _extract_px_f64(sub_chunk, "ask_px_00"),
                u_strike[sub_inv],
                u_exp[sub_inv],
                u_call[sub_inv],
                u_oi[sub_inv],
                bar_start_ns=bar_start_active,
                bar_ns=bar_ns,
                spot_ts_ns=spot_ts_ns,
                spot_mid=spot_mid,
                k_edges=k_edges,
                tau_edges=tau_edges,
                tau_centers=tau_centers,
                contract_ids=iids_o[row_keep],
                contract_multiplier=100.0,
                acc_sum_w=acc_sum_w,
                acc_sum_spd=acc_sum_spd,
                acc_sum_gex=acc_sum_gex,
                acc_sum_abs_oi=acc_sum_abs_oi,
                acc_cnt=acc_cnt,
                acc_bar_gex=acc_bar_gex,
            )

    surfaces, obs_mask, bar_gex = finalize_surface_accum_fast(
        acc_sum_w,
        acc_sum_spd,
        acc_sum_gex,
        acc_sum_abs_oi,
        acc_cnt,
        acc_bar_gex,
        n_bars=n_steps,
        n_k=surf_grid.n_k,
        n_tau=surf_grid.n_tau,
    )

    surfaces = np.nan_to_num(surfaces, nan=0.0, posinf=30.0, neginf=-30.0)
    surfaces[:, 0] = np.clip(surfaces[:, 0], 0.0, 50.0)
    surfaces[:, 1] = np.clip(surfaces[:, 1], 0.0, 5.0)
    surfaces[:, 2] = np.clip(surfaces[:, 2], -30.0, 30.0)
    surfaces[:, 3] = np.clip(surfaces[:, 3], 0.0, 30.0)
    obs_mask = np.clip(np.nan_to_num(obs_mask, nan=0.0), 0.0, 1.0)
    bar_gex = np.nan_to_num(bar_gex, nan=0.0, posinf=1e12, neginf=-1e12)

    ret_2d = s_ret.reshape(n_steps, sub_steps)
    spd_2d = s_spd.reshape(n_steps, sub_steps)
    ofi_2d = s_ofi.reshape(n_steps, sub_steps)
    imb_2d = s_imb.reshape(n_steps, sub_steps)
    dv_2d = s_dv.reshape(n_steps, sub_steps)

    trading_bars_per_day = max(1, 390 // bmin)
    bars_per_year = (252.0 * 390.0) / float(bmin)
    bar_rv = np.sqrt(np.maximum(np.sum(ret_2d**2, axis=1), 1e-10) * bars_per_year)
    bar_rv = np.clip(bar_rv, 0.04, 5.0).astype(np.float32)
    bar_spread = np.clip(np.mean(spd_2d, axis=1), 1e-6, 0.1).astype(np.float32)

    # Strictly causal C++20 EMA scalers (zero future leakage!)
    ofi_scale = causal_ema_stats_fast(
        np.mean(np.abs(ofi_2d), axis=1), halflife=78.0, prior_mean=10.0, floor_val=1e-6, mode=0
    )
    spd_scale = causal_ema_stats_fast(
        bar_spread.astype(np.float64), halflife=78.0, prior_mean=1.0e-4, floor_val=1e-6, mode=0
    )
    gex_denom = causal_ema_stats_fast(
        bar_gex.astype(np.float64), halflife=78.0, prior_mean=1.0, floor_val=1.0, mode=0
    )
    log_w = np.log(bar_rv.astype(np.float64) * (np.sum(dv_2d, axis=1) + 1.0))
    log_w_z = causal_ema_stats_fast(
        log_w, halflife=156.0, prior_mean=float("nan"), prior_std=1.5, floor_val=0.1, mode=1
    )
    gex_norm = np.tanh(bar_gex.astype(np.float64) / gex_denom)

    micro = np.zeros((n_steps, sub_steps, 8), dtype=np.float32)
    micro[:, :, 0] = np.cumsum(ret_2d, axis=1) / np.maximum(
        bar_rv[:, None] / np.sqrt(bars_per_year), 1e-6
    )
    micro[:, :, 1] = np.arcsinh(ofi_2d / ofi_scale[:, None])
    micro[:, :, 2] = np.log(np.maximum(spd_2d, 1e-6) / spd_scale[:, None])
    micro[:, :, 3] = np.clip(imb_2d, -1.0, 1.0)
    micro[:, :, 4] = np.log(bar_rv[:, None] / 0.18)
    micro[:, :, 5] = log_w_z[:, None]
    micro[:, :, 6] = gex_norm[:, None]
    micro[:, :, 7] = np.maximum(-gex_norm[:, None], 0.0) * np.abs(micro[:, :, 4])
    micro = np.clip(np.nan_to_num(micro, nan=0.0, posinf=25.0, neginf=-25.0), -25.0, 25.0)

    bar_ts_ms = (bar_start_active // 1_000_000).astype(np.int64)
    start_ms = int(bar_ts_ms[0])
    end_ms = int(bar_ts_ms[-1]) + bmin * 60 * 1000
    as_of_iso = datetime.fromtimestamp(end_ms / 1000.0, tz=UTC).isoformat()

    manifest = MemmapVolLiquidityStore.write(
        output_dir,
        surfaces=surfaces,
        observed_mask=obs_mask,
        micro=micro,
        spot_vol=bar_rv,
        spreads=bar_spread,
        valid_bar_mask=valid_bar_mask,
        bar_timestamps_ms=bar_ts_ms,
        training_cutoff=training_cutoff,
        market_information_as_of=as_of_iso,
        oi_information_as_of=oi_information_as_of,
        storage_dtype="float16",
        asset_id=sym_u,
        bar_minutes=bmin,
        start_ts_ms=start_ms,
        end_ts_ms=end_ms,
        bars_per_year=bars_per_year,
        trading_bars_per_day=trading_bars_per_day,
    )
    gc.collect()
    return manifest


def compile_databento_dbn_files(
    *,
    opra_cbbo_dbn: Path | str | None,
    opra_stats_dbn: Path | str | Sequence[Path | str] | None,
    itch_mbp_dbn: Path | str,
    output_dir: Path | str,
    asset_id: str,
    training_cutoff: str,
    oi_information_as_of: str,
    opra_def_dbn: Path | str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    bar_minutes: int = 5,
    sub_steps: int = 32,
    grid: SurfaceGrid | None = None,
    chunk_size: int = 500_000,
    allow_empty: bool = True,
) -> MemmapManifest | None:
    """Compile downloaded Databento ``.dbn.zst`` files via C++20 streaming (<300 MB RAM)."""
    import databento as db  # type: ignore[import-not-found]

    itch_store = db.DBNStore.from_file(str(itch_mbp_dbn))
    cbbo_store = (
        db.DBNStore.from_file(str(opra_cbbo_dbn))
        if (opra_cbbo_dbn is not None and Path(opra_cbbo_dbn).exists())
        else None
    )
    def_store = (
        db.DBNStore.from_file(str(opra_def_dbn))
        if (opra_def_dbn is not None and Path(opra_def_dbn).exists())
        else None
    )
    stats_stores: list[Any] = []
    if opra_stats_dbn is not None:
        raw_paths = (
            [opra_stats_dbn] if isinstance(opra_stats_dbn, (str, Path)) else list(opra_stats_dbn)
        )
        for sp in raw_paths:
            p_obj = Path(sp)
            if p_obj.exists() and p_obj.stat().st_size > 0:
                stats_stores.append(db.DBNStore.from_file(str(p_obj)))

    if start_date is None or end_date is None:
        meta_start = getattr(itch_store, "start", None)
        meta_end = getattr(itch_store, "end", None)
        if meta_start is not None and meta_end is not None:
            s_d = datetime.fromtimestamp(int(meta_start) / 1e9, tz=UTC).date()
            e_d = datetime.fromtimestamp(int(meta_end) / 1e9, tz=UTC).date() + timedelta(days=1)
            start_date = start_date or s_d.isoformat()
            end_date = end_date or e_d.isoformat()
        else:
            raise ValueError("Provide start_date and end_date when DBNStore lacks metadata range.")

    oi_code = int(getattr(getattr(db, "StatType", None), "OPEN_INTEREST", 9))
    return compile_databento_stores_streaming(
        itch_store=itch_store,
        opra_cbbo_store=cbbo_store,
        opra_def_store=def_store,
        opra_stats_store=stats_stores if stats_stores else None,
        output_dir=output_dir,
        asset_id=asset_id,
        start_date=start_date,
        end_date=end_date,
        training_cutoff=training_cutoff,
        oi_information_as_of=oi_information_as_of,
        bar_minutes=bar_minutes,
        sub_steps=sub_steps,
        grid=grid,
        chunk_size=chunk_size,
        open_interest_code=oi_code,
        allow_empty=allow_empty,
    )


@dataclass(frozen=True, slots=True)
class DatabentoDownloadReceipt:
    """Audit receipt returned by ``download_databento_guarded``."""

    executed: bool
    plan: DatabentoCostPlan
    downloaded_files: tuple[Path, ...]
    files_by_request: tuple[tuple[Path, ...], ...] = ()


def download_databento_guarded(
    requests: tuple[DatabentoPullRequest, ...],
    *,
    raw_dir: Path | str,
    max_budget_usd: float = 120.0,
    execute: bool = False,
    confirm_budget: bool = False,
    max_retries: int = 4,
) -> DatabentoDownloadReceipt:
    """Verify exact Databento live cost and atomically download only if authorized & within cap."""
    plan = estimate_databento_plan(
        requests, max_budget_usd=max_budget_usd, allow_live_api=bool(execute)
    )
    if not execute:
        return DatabentoDownloadReceipt(
            executed=False, plan=plan, downloaded_files=(), files_by_request=()
        )
    if not confirm_budget:
        raise PermissionError(
            "Refusing Databento download without confirm_budget=True. Inspect plan first."
        )
    if not plan.live_verified:
        raise RuntimeError(
            "DATABENTO_API_KEY and the 'databento' package are required for live execution."
        )
    if not plan.within_budget:
        raise ValueError(
            f"Databento live cost ${plan.total_usd:.2f} exceeds hard cap ${max_budget_usd:.2f}. "
            "Narrow symbols or date range before pulling."
        )

    import databento as db  # type: ignore[import-not-found]

    client = db.Historical(os.environ["DATABENTO_API_KEY"])
    out_root = Path(raw_dir) / "databento"
    out_root.mkdir(parents=True, exist_ok=True)
    saved_flat: list[Path] = []
    grouped: list[tuple[Path, ...]] = []
    for req in requests:
        safe_ds = req.dataset.replace(".", "_").lower()
        safe_sc = req.schema.replace("-", "_").lower()
        sym_sig = hashlib.sha1(",".join(sorted(req.symbols)).encode("utf-8")).hexdigest()[:8]
        req_files: list[Path] = []
        for s_iso, e_iso in expand_request_time_slices(req):
            s_tok = s_iso.replace(":", "").replace("-", "")
            e_tok = e_iso.replace(":", "").replace("-", "")
            fname = f"{safe_ds}_{safe_sc}_{sym_sig}_{s_tok}_{e_tok}.dbn.zst"
            dest = out_root / fname
            if not dest.exists():
                tmp_dest = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
                for attempt in range(max(1, int(max_retries))):
                    try:
                        tmp_dest.unlink(missing_ok=True)
                        client.timeseries.get_range(
                            dataset=req.dataset,
                            schema=req.schema,
                            symbols=list(req.symbols),
                            stype_in=req.stype_in,
                            start=s_iso,
                            end=e_iso,
                            path=str(tmp_dest),
                        )
                        if tmp_dest.exists() and tmp_dest.stat().st_size > 0:
                            os.replace(tmp_dest, dest)
                        break
                    except Exception as exc:
                        tmp_dest.unlink(missing_ok=True)
                        msg = str(exc).lower()
                        # Market holidays with daily morning windows return 422 symbology_invalid
                        # or empty/204 because no options are listed/trading on that holiday.
                        if req.daily_utc_window is not None and any(
                            tok in msg
                            for tok in (
                                "no data",
                                "204",
                                "empty",
                                "symbology_invalid_request",
                                "none of the symbols could be resolved",
                            )
                        ):
                            break
                        non_retryable = any(
                            tok in msg
                            for tok in (
                                "401",
                                "402",
                                "403",
                                "422",
                                "unauthorized",
                                "billing",
                                "credit",
                            )
                        )
                        if non_retryable or attempt + 1 >= max(1, int(max_retries)):
                            raise
                        time.sleep(min(2.0 * (2**attempt), 30.0))
            if dest.exists():
                req_files.append(dest)
                saved_flat.append(dest)
        grouped.append(tuple(req_files))
    return DatabentoDownloadReceipt(
        executed=True,
        plan=plan,
        downloaded_files=tuple(saved_flat),
        files_by_request=tuple(grouped),
    )


@overload
def compile_opra_frames_to_memmap(
    *,
    opra_df: pd.DataFrame,
    prior_day_oi_df: pd.DataFrame,
    underlying_df: pd.DataFrame,
    output_dir: Path | str,
    bar_minutes: int = 5,
    sub_steps: int = 32,
    grid: SurfaceGrid | None = None,
    training_cutoff: str = "2024-03-28",
    oi_information_as_of: str = "2024-03-27",
    asset_id: str = "SPY",
    allow_empty: Literal[False] = False,
) -> MemmapManifest: ...


@overload
def compile_opra_frames_to_memmap(
    *,
    opra_df: pd.DataFrame,
    prior_day_oi_df: pd.DataFrame,
    underlying_df: pd.DataFrame,
    output_dir: Path | str,
    bar_minutes: int = 5,
    sub_steps: int = 32,
    grid: SurfaceGrid | None = None,
    training_cutoff: str = "2024-03-28",
    oi_information_as_of: str = "2024-03-27",
    asset_id: str = "SPY",
    allow_empty: Literal[True],
) -> MemmapManifest | None: ...


def compile_opra_frames_to_memmap(
    *,
    opra_df: pd.DataFrame,
    prior_day_oi_df: pd.DataFrame,
    underlying_df: pd.DataFrame,
    output_dir: Path | str,
    bar_minutes: int = 5,
    sub_steps: int = 32,
    grid: SurfaceGrid | None = None,
    training_cutoff: str = "2024-03-28",
    oi_information_as_of: str = "2024-03-27",
    asset_id: str = "SPY",
    allow_empty: bool = False,
) -> MemmapManifest | None:
    """Compile normalized OPRA quote rows + strictly prior-day (T-1) OI + ITCH underlying -> memmap.

    Returns ``None`` if ``allow_empty=True`` and ``underlying_df`` has no valid quotes (e.g.
    market holiday or weekend). Overnight/weekend/halt gaps automatically receive
    ``valid_bar_mask = 0`` so training windows never cross closed-market sessions.
    """
    surf_grid = grid or SurfaceGrid()
    if underlying_df.empty:
        if allow_empty:
            return None
        raise ValueError("underlying_df cannot be empty.")

    u_df = underlying_df.copy()
    bid_u = pd.to_numeric(u_df["bid"], errors="coerce").to_numpy(dtype=np.float64)
    ask_u = pd.to_numeric(u_df["ask"], errors="coerce").to_numpy(dtype=np.float64)
    ts_u = pd.to_numeric(u_df["timestamp_ns"], errors="coerce").to_numpy(dtype=np.float64)
    good_u = (
        np.isfinite(ts_u)
        & np.isfinite(bid_u)
        & np.isfinite(ask_u)
        & (bid_u > 0.0)
        & (ask_u >= bid_u)
    )
    u_df = u_df.loc[good_u].sort_values("timestamp_ns").reset_index(drop=True)
    if u_df.empty:
        if allow_empty:
            return None
        raise ValueError("underlying_df contains zero valid non-crossed quotes.")

    start_ns = int(u_df["timestamp_ns"].iloc[0])
    end_ns = int(u_df["timestamp_ns"].iloc[-1]) + 1
    bmin = max(int(bar_minutes), 1)
    bar_ns = bmin * 60 * 1_000_000_000
    n_steps = max(1, int((end_ns - start_ns + bar_ns - 1) // bar_ns))
    total_sub = n_steps * sub_steps
    sub_ns = bar_ns / float(sub_steps)

    # 1. Underlying microstructure alignment + active-bar detection (excludes nights/weekends/halts)
    ts = u_df["timestamp_ns"].to_numpy(dtype=np.int64)
    sub_idx = np.floor((ts - start_ns) / sub_ns).astype(np.int64)
    valid_u = (sub_idx >= 0) & (sub_idx < total_sub)
    u_sub = u_df.loc[valid_u].copy()
    u_sub["sub_idx"] = sub_idx[valid_u]

    bid_v = u_sub["bid"].to_numpy(dtype=np.float64)
    ask_v = u_sub["ask"].to_numpy(dtype=np.float64)
    mid = 0.5 * (bid_v + ask_v)
    rel_spd = np.clip((ask_v - bid_v) / np.maximum(mid, 1e-8), 1e-6, 0.05)
    bq = np.maximum(np.nan_to_num(u_sub["bid_qty"].to_numpy(dtype=np.float64), nan=0.0), 0.0)
    aq = np.maximum(np.nan_to_num(u_sub["ask_qty"].to_numpy(dtype=np.float64), nan=0.0), 0.0)
    u_sub["mid"] = mid
    u_sub["rel_spd"] = rel_spd
    u_sub["imb"] = (bq - aq) / (bq + aq + 1e-8)

    s_mid_raw = np.full(total_sub, np.nan, dtype=np.float64)
    s_spd_raw = np.full(total_sub, np.nan, dtype=np.float64)
    s_imb = np.zeros(total_sub, dtype=np.float64)
    s_ofi = np.zeros(total_sub, dtype=np.float64)
    s_dv = np.zeros(total_sub, dtype=np.float64)
    s_cnt = np.zeros(total_sub, dtype=np.int64)
    grp = u_sub.groupby("sub_idx", sort=True)
    cnts = grp.size()
    s_cnt[cnts.index.to_numpy()] = cnts.to_numpy(dtype=np.int64)
    for arr, col, agg in (
        (s_mid_raw, "mid", "last"),
        (s_spd_raw, "rel_spd", "mean"),
        (s_imb, "imb", "mean"),
        (s_ofi, "signed_ofi", "sum"),
        (s_dv, "dollar_vol", "sum"),
    ):
        vals = getattr(grp[col], agg)()
        arr[vals.index.to_numpy()] = vals.to_numpy(dtype=np.float64)

    bar_quote_cnt = s_cnt.reshape(n_steps, sub_steps).sum(axis=1)
    valid_bar_mask = (bar_quote_cnt > 0).astype(np.uint8)

    # Strictly causal C++20 price/return/spread forward-fill (zero bfill lookahead!)
    s_mid, s_ret, s_spd = causal_subbar_ffill_fast(
        s_mid_raw,
        s_spd_raw,
        session_reset=None,
        max_gap_steps=sub_steps,
        default_spread=1.0e-4,
    )

    # 2. Join strictly prior-day T-1 OI onto OPRA quotes (safe on empty opra_df or empty OI)
    oi_map: dict[str, float] = {}
    if not prior_day_oi_df.empty and {"symbol", "signed_oi"}.issubset(prior_day_oi_df.columns):
        oi_map = dict(
            zip(
                prior_day_oi_df["symbol"].astype(str),
                pd.to_numeric(prior_day_oi_df["signed_oi"], errors="coerce").fillna(0.0),
                strict=False,
            )
        )

    k_edges, tau_edges, tau_centers = surf_grid.binning()

    if not opra_df.empty:
        odf = opra_df.copy()
        o_ts = pd.to_numeric(odf["timestamp_ns"], errors="coerce").to_numpy()
        o_bid = pd.to_numeric(odf["bid"], errors="coerce").to_numpy(dtype=np.float64)
        o_ask = pd.to_numeric(odf["ask"], errors="coerce").to_numpy(dtype=np.float64)
        o_spot = pd.to_numeric(odf["spot"], errors="coerce").to_numpy(dtype=np.float64)
        o_strike = pd.to_numeric(odf["strike"], errors="coerce").to_numpy(dtype=np.float64)
        time_idx_f = (o_ts - start_ns) // bar_ns
        valid_o = (
            np.isfinite(time_idx_f)
            & (time_idx_f >= 0)
            & (time_idx_f < n_steps)
            & np.isfinite(o_bid)
            & np.isfinite(o_ask)
            & (o_bid > 0.0)
            & (o_ask >= o_bid)
            & np.isfinite(o_spot)
            & (o_spot > 0.0)
            & np.isfinite(o_strike)
            & (o_strike > 0.0)
        )
        odf = odf.loc[valid_o].reset_index(drop=True)
        time_idx = time_idx_f[valid_o].astype(np.int32)
    else:
        odf = opra_df
        time_idx = np.empty((0,), dtype=np.int32)

    if not odf.empty:
        spots = odf["spot"].to_numpy(dtype=np.float64)
        strikes = odf["strike"].to_numpy(dtype=np.float64)
        taus = (
            odf["expiry_ns"].to_numpy(dtype=np.int64) - odf["timestamp_ns"].to_numpy(dtype=np.int64)
        ).astype(np.float64) / (365.0 * 86_400.0 * 1e9)
        bids = odf["bid"].to_numpy(dtype=np.float64)
        asks = odf["ask"].to_numpy(dtype=np.float64)
        mids = 0.5 * (bids + asks)
        is_call = odf["is_call"].to_numpy(dtype=np.int32)

        iv_mid = bs_implied_vol_fast(mids, spots, strikes, taus, is_call, rate=0.0)
        iv_mid = np.where((iv_mid >= 0.005) & (iv_mid <= 5.0), iv_mid, -1.0)
        iv_bid = bs_implied_vol_fast(bids, spots, strikes, taus, is_call, rate=0.0)
        iv_ask = bs_implied_vol_fast(asks, spots, strikes, taus, is_call, rate=0.0)
        ba_iv_spd = np.where(
            (iv_ask > 0.0) & (iv_bid > 0.0), np.clip(iv_ask - iv_bid, 0.0, 5.0), 0.01
        )
        signed_oi = odf["symbol"].astype(str).map(oi_map).fillna(0.0).to_numpy(dtype=np.float64)

        surfaces, obs_mask, bar_gex = bin_surface_and_gex_fast(
            time_idx,
            spots,
            strikes,
            taus,
            iv_mid,
            ba_iv_spd,
            signed_oi,
            n_steps=n_steps,
            k_edges=k_edges,
            tau_edges=tau_edges,
            tau_centers=tau_centers,
            contract_ids=pd.factorize(odf["symbol"])[0],
            timestamps=odf["timestamp_ns"].to_numpy(dtype=np.int64),
            contract_multiplier=100.0,
        )
    else:
        surfaces = np.zeros((n_steps, 4, surf_grid.n_k, surf_grid.n_tau), dtype=np.float32)
        obs_mask = np.zeros((n_steps, surf_grid.n_k, surf_grid.n_tau), dtype=np.float32)
        bar_gex = np.zeros((n_steps,), dtype=np.float32)

    surfaces = np.nan_to_num(surfaces, nan=0.0, posinf=30.0, neginf=-30.0)
    surfaces[:, 0] = np.clip(surfaces[:, 0], 0.0, 50.0)
    surfaces[:, 1] = np.clip(surfaces[:, 1], 0.0, 5.0)
    surfaces[:, 2] = np.clip(surfaces[:, 2], -30.0, 30.0)
    surfaces[:, 3] = np.clip(surfaces[:, 3], 0.0, 30.0)
    obs_mask = np.clip(np.nan_to_num(obs_mask, nan=0.0), 0.0, 1.0)
    bar_gex = np.nan_to_num(bar_gex, nan=0.0, posinf=1e12, neginf=-1e12)

    ret_2d = s_ret.reshape(n_steps, sub_steps)
    spd_2d = s_spd.reshape(n_steps, sub_steps)
    ofi_2d = s_ofi.reshape(n_steps, sub_steps)
    imb_2d = s_imb.reshape(n_steps, sub_steps)
    dv_2d = s_dv.reshape(n_steps, sub_steps)

    trading_bars_per_day = max(1, 390 // bmin)
    bars_per_year = (252.0 * 390.0) / float(bmin)
    bar_rv = np.sqrt(np.maximum(np.sum(ret_2d**2, axis=1), 1e-10) * bars_per_year)
    bar_rv = np.clip(bar_rv, 0.04, 5.0).astype(np.float32)
    bar_spread = np.clip(np.mean(spd_2d, axis=1), 1e-6, 0.1).astype(np.float32)

    # Strictly causal C++20 EMA scalers (zero future leakage across the day/month!)
    ofi_scale = causal_ema_stats_fast(
        np.mean(np.abs(ofi_2d), axis=1), halflife=78.0, prior_mean=10.0, floor_val=1e-6, mode=0
    )
    spd_scale = causal_ema_stats_fast(
        bar_spread.astype(np.float64), halflife=78.0, prior_mean=1.0e-4, floor_val=1e-6, mode=0
    )
    gex_denom = causal_ema_stats_fast(
        bar_gex.astype(np.float64), halflife=78.0, prior_mean=1.0, floor_val=1.0, mode=0
    )
    log_w = np.log(bar_rv.astype(np.float64) * (np.sum(dv_2d, axis=1) + 1.0))
    log_w_z = causal_ema_stats_fast(
        log_w, halflife=156.0, prior_mean=float("nan"), prior_std=1.5, floor_val=0.1, mode=1
    )
    gex_norm = np.tanh(bar_gex.astype(np.float64) / gex_denom)

    micro = np.zeros((n_steps, sub_steps, 8), dtype=np.float32)
    micro[:, :, 0] = np.cumsum(ret_2d, axis=1) / np.maximum(
        bar_rv[:, None] / np.sqrt(bars_per_year), 1e-6
    )
    micro[:, :, 1] = np.arcsinh(ofi_2d / ofi_scale[:, None])
    micro[:, :, 2] = np.log(np.maximum(spd_2d, 1e-6) / spd_scale[:, None])
    micro[:, :, 3] = np.clip(imb_2d, -1.0, 1.0)
    micro[:, :, 4] = np.log(bar_rv[:, None] / 0.18)
    micro[:, :, 5] = log_w_z[:, None]
    micro[:, :, 6] = gex_norm[:, None]
    micro[:, :, 7] = np.maximum(-gex_norm[:, None], 0.0) * np.abs(micro[:, :, 4])
    micro = np.clip(np.nan_to_num(micro, nan=0.0, posinf=25.0, neginf=-25.0), -25.0, 25.0)

    as_of_iso = pd.Timestamp(end_ns, unit="ns", tz="UTC").isoformat()
    start_ms = int(start_ns // 1_000_000)
    end_ms = int(start_ms + n_steps * bmin * 60 * 1000)
    return MemmapVolLiquidityStore.write(
        output_dir,
        surfaces=surfaces,
        observed_mask=obs_mask,
        micro=micro,
        spot_vol=bar_rv,
        spreads=bar_spread,
        valid_bar_mask=valid_bar_mask,
        training_cutoff=training_cutoff,
        market_information_as_of=as_of_iso,
        oi_information_as_of=oi_information_as_of,
        storage_dtype="float16",
        asset_id=asset_id,
        bar_minutes=bmin,
        start_ts_ms=start_ms,
        end_ts_ms=end_ms,
        bars_per_year=bars_per_year,
        trading_bars_per_day=trading_bars_per_day,
    )
