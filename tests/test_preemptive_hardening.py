"""Adversarial edge-case tests: gaps, outages, holidays, 404 bookTicker, us timestamps, leakage."""

from __future__ import annotations

import json
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from fin_jepa.data.crypto_etl import (
    are_crypto_downloads_complete,
    compile_crypto_memmap_from_files,
    compile_crypto_memmap_shard,
    download_deribit_option_trades,
    normalize_timestamps_to_ms,
)
from fin_jepa.data.databento_etl import compile_opra_frames_to_memmap
from fin_jepa.data.memmap_store import GPUResidentVolLiquidityBatcher, MemmapVolLiquidityStore
from fin_jepa.models.navl_aw_jepa import MODEL_PRESETS, NAVLAWJEPA
from fin_jepa.runtime.resilient_io import ResumableLedger
from fin_jepa.surface.no_arbitrage import static_arbitrage_diagnostics

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from colab_train_blackwell import build_parser, run_preflight, run_training  # noqa: E402


def _make_agg_df(
    start_ms: int,
    n_steps: int,
    *,
    bar_minutes: int = 5,
    seed: int = 1,
    gap_bars: tuple[int, int] | None = None,
    wide_spread_after: int | None = None,
    crash_after: int | None = None,
    ts_multiplier: int = 1,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    bar_ms = bar_minutes * 60 * 1000
    rows_ts: list[int] = []
    rows_px: list[float] = []
    rows_qty: list[float] = []
    rows_bm: list[bool] = []
    spot = 42_000.0
    for b in range(n_steps):
        if gap_bars is not None and gap_bars[0] <= b < gap_bars[1]:
            continue
        if crash_after is not None and b >= crash_after:
            spot *= 0.85 if b == crash_after else float(np.exp(rng.normal(0.0, 0.08)))
        else:
            spot *= float(np.exp(rng.normal(0.0, 0.001)))
        half_spd = 0.004 if (wide_spread_after is not None and b >= wide_spread_after) else 0.0002
        for k in range(32):
            ts_base = start_ms + b * bar_ms + int(k * (bar_ms // 32)) + 500
            # Alternating buyer-initiated (False) and seller-initiated (True) prints
            is_sell = bool(k % 2 == 1)
            px = spot * (1.0 - half_spd if is_sell else 1.0 + half_spd)
            qty = float(rng.uniform(0.5, 5.0)) * (
                100.0 if (crash_after is not None and b >= crash_after) else 1.0
            )
            rows_ts.append(ts_base * ts_multiplier)
            rows_px.append(px)
            rows_qty.append(qty)
            rows_bm.append(is_sell)
    return pd.DataFrame(
        {
            "transact_time": rows_ts,
            "price": rows_px,
            "quantity": rows_qty,
            "is_buyer_maker": rows_bm,
        }
    )


def test_missing_bookticker_uses_nondegenerate_causal_effective_spread(tmp_path: Path) -> None:
    """Post-April 2024 Binance 404 bookTicker must fall back to time-varying trade-bounce spread."""
    start_ms = int(datetime(2024, 6, 1, 0, 0, 0, tzinfo=UTC).timestamp() * 1000)
    n_steps = 40
    end_ms = start_ms + n_steps * 5 * 60 * 1000
    agg_df = _make_agg_df(start_ms, n_steps, seed=11, wide_spread_after=20)

    manifest = compile_crypto_memmap_shard(
        deribit_trades=[],
        agg_trades_df=agg_df,
        book_ticker_df=None,
        start_ts_ms=start_ms,
        end_ts_ms=end_ms,
        output_dir=tmp_path / "no_bt_shard",
        asset_id="BTC",
    )
    assert manifest.valid_bars == n_steps
    store = MemmapVolLiquidityStore(tmp_path / "no_bt_shard")
    _, _, _, micro, _, spreads = store.open_arrays(verify_checksums=True)
    # Effective spread in second half (wide_spread_after=20) must be dramatically higher than first
    assert float(spreads[22:].mean()) > 5.0 * float(spreads[:18].mean())
    assert float(np.std(spreads)) > 1e-4
    assert np.isfinite(micro).all()


def test_microsecond_timestamps_empty_zips_null_json_and_crossed_quotes(tmp_path: Path) -> None:
    """2025 us timestamps, empty/header-only ZIPs, null JSON, bogus 99999% IV, crossed quotes."""
    # Direct unit test for timestamp normalizer (s, ms, us, ns)
    base_ms = 1_735_689_600_000
    for mult in (1e-3, 1.0, 1e3, 1e6):
        norm = normalize_timestamps_to_ms(np.array([base_ms * mult], dtype=np.float64))
        assert int(norm[0]) == base_ms

    start_ms = int(datetime(2025, 1, 1, 0, 0, 0, tzinfo=UTC).timestamp() * 1000)
    n_steps = 24
    end_ms = start_ms + n_steps * 5 * 60 * 1000
    # Microsecond (16-digit) aggTrades archive
    agg_us = _make_agg_df(start_ms, n_steps, seed=22, ts_multiplier=1000)
    agg_zip = tmp_path / "agg_2025.zip"
    with zipfile.ZipFile(agg_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("agg.csv", agg_us.to_csv(index=False))

    # Empty & header-only ZIPs + crossed bookTicker ZIP
    empty_zip = tmp_path / "empty.zip"
    with zipfile.ZipFile(empty_zip, "w") as zf:
        zf.writestr("empty.csv", "")
    header_only_zip = tmp_path / "header_only.zip"
    with zipfile.ZipFile(header_only_zip, "w") as zf:
        zf.writestr(
            "bt.csv", "transaction_time,best_bid_price,best_bid_qty,best_ask_price,best_ask_qty\n"
        )
    crossed_bt = pd.DataFrame(
        {
            "transaction_time": [start_ms + 1000, start_ms + 2000],
            "best_bid_price": [42005.0, -5.0],
            "best_bid_qty": [1.0, 1.0],
            "best_ask_price": [42000.0, 42000.0],  # crossed ask < bid & negative bid
            "best_ask_qty": [1.0, 1.0],
        }
    )
    crossed_zip = tmp_path / "crossed_bt.zip"
    with zipfile.ZipFile(crossed_zip, "w") as zf:
        zf.writestr("bt.csv", crossed_bt.to_csv(index=False))

    # Deribit JSONL with null fields, malformed line, and absurd IV=99999% print
    deribit_path = tmp_path / "deribit_bad.jsonl"
    deribit_lines = [
        "{broken json line",
        json.dumps({"timestamp": None, "instrument_name": "BTC-31JAN25-42000-C"}),
        json.dumps(
            {
                "timestamp": start_ms + 60_000,
                "instrument_name": "BTC-31JAN25-42000-C",
                "direction": "buy",
                "amount": 1.0,
                "price": None,
                "iv": 99999.0,  # bogus outlier print -> must be rejected/clamped safely
                "index_price": None,
            }
        ),
        json.dumps(
            {
                "timestamp": start_ms + 120_000,
                "instrument_name": "BTC-31JAN25-42000-C",
                "direction": "buy",
                "amount": 2.0,
                "price": 0.05,
                "iv": 60.0,
                "index_price": 42000.0,
            }
        ),
    ]
    deribit_path.write_text("\n".join(deribit_lines) + "\n", encoding="utf-8")

    manifest = compile_crypto_memmap_from_files(
        deribit_jsonl_paths=[deribit_path],
        agg_zip_paths=[empty_zip, agg_zip],
        book_ticker_zip_paths=[empty_zip, header_only_zip, crossed_zip],
        start_ts_ms=start_ms,
        end_ts_ms=end_ms,
        output_dir=tmp_path / "streamed_2025",
        asset_id="BTC",
        chunksize=64,  # force multi-chunk streaming path
    )
    assert manifest.valid_bars == n_steps
    store = MemmapVolLiquidityStore(tmp_path / "streamed_2025")
    _, surf, _, micro, vol, spd = store.open_arrays(verify_checksums=True)
    assert np.isfinite(surf).all()
    assert np.isfinite(micro).all()
    assert np.isfinite(vol).all()
    assert np.isfinite(spd).all()


def test_strictly_causal_normalization_has_zero_future_leakage(tmp_path: Path) -> None:
    """Injecting a violent crash on bars [40..79] must NOT change bars [0..39] by a single bit."""
    start_ms = int(datetime(2024, 2, 1, 0, 0, 0, tzinfo=UTC).timestamp() * 1000)
    n_steps = 80
    end_ms = start_ms + n_steps * 5 * 60 * 1000

    agg_calm = _make_agg_df(start_ms, n_steps, seed=7)
    agg_crash = _make_agg_df(start_ms, n_steps, seed=7, crash_after=40)

    compile_crypto_memmap_shard(
        deribit_trades=[],
        agg_trades_df=agg_calm,
        book_ticker_df=None,
        start_ts_ms=start_ms,
        end_ts_ms=end_ms,
        output_dir=tmp_path / "calm",
        asset_id="BTC",
    )
    compile_crypto_memmap_shard(
        deribit_trades=[],
        agg_trades_df=agg_crash,
        book_ticker_df=None,
        start_ts_ms=start_ms,
        end_ts_ms=end_ms,
        output_dir=tmp_path / "crash",
        asset_id="BTC",
    )
    _, s1, _, m1, v1, p1 = MemmapVolLiquidityStore(tmp_path / "calm").open_arrays()
    _, s2, _, m2, v2, p2 = MemmapVolLiquidityStore(tmp_path / "crash").open_arrays()

    assert np.array_equal(s1[:40], s2[:40])
    assert np.array_equal(m1[:40], m2[:40])
    assert np.array_equal(v1[:40], v2[:40])
    assert np.array_equal(p1[:40], p2[:40])
    # Second half MUST differ (sanity check that crash actually occurred)
    assert not np.array_equal(m1[40:], m2[40:])


def test_outage_gap_and_equity_holiday_excluded_from_training_windows(tmp_path: Path) -> None:
    """Outage bars and equity holidays/overnight gaps must never appear inside sampled windows."""
    start_ms = int(datetime(2024, 3, 1, 0, 0, 0, tzinfo=UTC).timestamp() * 1000)
    n_steps = 90
    end_ms = start_ms + n_steps * 5 * 60 * 1000
    # 10-bar exchange outage in [35, 45)
    agg_gap = _make_agg_df(start_ms, n_steps, seed=9, gap_bars=(35, 45))
    compile_crypto_memmap_shard(
        deribit_trades=[],
        agg_trades_df=agg_gap,
        book_ticker_df=None,
        start_ts_ms=start_ms,
        end_ts_ms=end_ms,
        output_dir=tmp_path / "gap_shard",
        asset_id="BTC",
    )
    store = MemmapVolLiquidityStore(tmp_path / "gap_shard")
    vbm = store.open_valid_bar_mask(n_steps)
    assert int(vbm[35:45].sum()) == 0
    assert int(vbm[:35].sum()) == 35
    assert int(vbm[45:].sum()) == 45

    batcher = GPUResidentVolLiquidityBatcher.from_memmap(
        store, context_steps=4, horizons=(1, 4, 10), verify_checksums=True
    )
    win_len = 4 + 10
    for orig in batcher.valid_origin_indices_cpu.tolist():
        window_bars = range(orig, orig + win_len)
        assert all(not (35 <= b < 45) for b in window_bars)

    # Equity market holiday (empty underlying_df) returns None with allow_empty=True
    empty_df = pd.DataFrame(
        columns=["timestamp_ns", "bid", "ask", "bid_qty", "ask_qty", "signed_ofi", "dollar_vol"]
    )
    empty_opra = pd.DataFrame(
        columns=["timestamp_ns", "symbol", "strike", "expiry_ns", "is_call", "bid", "ask", "spot"]
    )
    empty_oi = pd.DataFrame(columns=["symbol", "signed_oi"])
    res = compile_opra_frames_to_memmap(
        opra_df=empty_opra,
        prior_day_oi_df=empty_oi,
        underlying_df=empty_df,
        output_dir=tmp_path / "holiday",
        allow_empty=True,
    )
    assert res is None


def test_multi_shard_concatenation_and_purged_walkforward_zero_leakage(tmp_path: Path) -> None:
    """Contiguous BTC shards stitch seamlessly; BTC->ETH seam is isolated; purge gap is exact."""
    bar_ms = 5 * 60 * 1000
    n_steps = 80
    t0 = int(datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC).timestamp() * 1000)
    t1 = t0 + n_steps * bar_ms
    t2 = t1 + n_steps * bar_ms

    # Contiguous BTC shard 1 & 2 + contemporaneous ETH shard 1
    for name, asset, s_ms, e_ms, seed in (
        ("btc_m1", "BTC", t0, t1, 1),
        ("btc_m2", "BTC", t1, t2, 2),
        ("eth_m1", "ETH", t0, t1, 3),
        ("eth_m2", "ETH", t1, t2, 4),
    ):
        compile_crypto_memmap_shard(
            deribit_trades=[],
            agg_trades_df=_make_agg_df(s_ms, n_steps, seed=seed),
            book_ticker_df=None,
            start_ts_ms=s_ms,
            end_ts_ms=e_ms,
            output_dir=tmp_path / name,
            asset_id=asset,
        )

    pool = GPUResidentVolLiquidityBatcher.from_memmaps(
        [tmp_path / "eth_m2", tmp_path / "btc_m1", tmp_path / "eth_m1", tmp_path / "btc_m2"],
        context_steps=4,
        horizons=(1, 4, 10),
        verify_checksums=True,
    )
    assert pool.n_steps == 4 * n_steps
    assert pool.segment_ids_cpu is not None
    # Contiguous BTC m1+m2 share segment 0; ETH m1+m2 share segment 1
    assert int(pool.segment_ids_cpu[0]) == int(pool.segment_ids_cpu[2 * n_steps - 1])
    assert int(pool.segment_ids_cpu[2 * n_steps - 1]) != int(pool.segment_ids_cpu[2 * n_steps])

    # Verify NO valid origin bridges BTC -> ETH boundary (index 2*n_steps)
    win_len = 4 + 10
    for orig in pool.valid_origin_indices_cpu.tolist():
        assert not (orig < 2 * n_steps < orig + win_len)

    # Purged walk-forward split by global wall-clock timestamp across BOTH BTC and ETH!
    splits = pool.build_purged_walkforward_splits(
        val_fraction=0.20, test_fraction=0.15, purge_bars=20
    )
    assert set(splits.keys()) == {"train", "val", "test"}
    assert pool.bar_timestamps_ms is not None
    ts = pool.bar_timestamps_ms

    # Furthest target bar timestamp in train MUST strictly precede earliest context bar in val
    train_max_target_ts = int(
        (ts[splits["train"].valid_origin_indices_cpu + (win_len - 1)]).max().item()
    )
    val_min_ctx_ts = int(ts[splits["val"].valid_origin_indices_cpu].min().item())
    val_max_target_ts = int(
        (ts[splits["val"].valid_origin_indices_cpu + (win_len - 1)]).max().item()
    )
    test_min_ctx_ts = int(ts[splits["test"].valid_origin_indices_cpu].min().item())

    assert train_max_target_ts < val_min_ctx_ts
    assert val_max_target_ts < test_min_ctx_ts


def test_deribit_10028_retry_same_ms_dedup_and_incomplete_download_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deribit 10028 retries safely, dedups same-ms overlap, and partial downloads block compile."""
    day_ts = int(datetime(2024, 1, 1, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
    calls = {"n": 0}

    def _fake_fetch(_url: str, **_kwargs: Any) -> bytes:
        calls["n"] += 1
        if calls["n"] == 1:
            return json.dumps({"error": {"code": 10028, "message": "too_many_requests"}}).encode()
        if calls["n"] == 2:
            return json.dumps(
                {
                    "result": {
                        "has_more": True,
                        "trades": [
                            {"trade_id": "t1", "timestamp": day_ts, "amount": 1.0},
                            {"trade_id": "t2", "timestamp": day_ts + 5, "amount": 2.0},
                        ],
                    }
                }
            ).encode()
        if calls["n"] == 3:
            # Overlap includes duplicate t2 plus new same-ms t3
            return json.dumps(
                {
                    "result": {
                        "has_more": False,
                        "trades": [
                            {"trade_id": "t2", "timestamp": day_ts + 5, "amount": 2.0},
                            {"trade_id": "t3", "timestamp": day_ts + 5, "amount": 3.0},
                        ],
                    }
                }
            ).encode()
        return json.dumps({"result": {"has_more": False, "trades": []}}).encode()

    monkeypatch.setattr("fin_jepa.data.crypto_etl.fetch_with_retry", _fake_fetch)
    monkeypatch.setattr("fin_jepa.data.crypto_etl.time.sleep", lambda _s: None)

    paths = download_deribit_option_trades(
        currency="BTC",
        start_date="2024-01-01",
        end_date="2024-01-01",
        raw_dir=tmp_path,
        execute=True,
        sleep_seconds=0.0,
    )
    saved_lines = [json.loads(ln) for ln in paths[0].read_text(encoding="utf-8").splitlines() if ln]
    assert [r["trade_id"] for r in saved_lines] == ["t1", "t2", "t3"]

    # Partial range completeness guard: day 2 not downloaded -> must report complete=False
    complete, stats = are_crypto_downloads_complete(
        currency="BTC",
        symbol="BTCUSDT",
        start_date="2024-01-01",
        end_date="2024-01-02",
        raw_dir=tmp_path,
    )
    assert complete is False
    assert stats["missing_deribit_days"] == 1

    # Even if binance day 1 is marked missing_upstream, day 2 still blocks compile
    b_ledger = ResumableLedger(
        tmp_path / "binance" / "BTCUSDT" / "aggTrades" / "binance_ledger.json"
    )
    b_ledger.mark("BTCUSDT:aggTrades:2024-01-01", "missing_upstream")
    complete2, _ = are_crypto_downloads_complete(
        currency="BTC",
        symbol="BTCUSDT",
        start_date="2024-01-01",
        end_date="2024-01-02",
        raw_dir=tmp_path,
    )
    assert complete2 is False


def test_preflight_oos_val_and_bf16_stability(tmp_path: Path) -> None:
    """Preflight check, RNG-isolated OOS val resume invariance, and BF16 autocast stability."""
    # 1. BF16 autocast forward + backward numerical stability
    torch.manual_seed(13)
    model = NAVLAWJEPA(MODEL_PRESETS["tiny"])
    surf = torch.rand(4, 4, 4, 16, 12) * 0.05 + 0.01
    micro = torch.randn(4, 4, 16, 8) * 0.5
    fut_s = torch.rand(4, 4, 4, 16, 12) * 0.05 + 0.01
    fut_m = torch.randn(4, 4, 16, 8) * 0.5
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        out = model(surf, micro, fut_s, fut_m)
    assert torch.isfinite(out["loss"])
    arb = static_arbitrage_diagnostics(
        out["w_fut_hat"], model.grid.k_tensor(), model.grid.tau_tensor()
    )
    assert arb.calendar_violation_rate == 0.0
    assert arb.butterfly_violation_rate == 0.0
    out["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    # 2. Preflight + OOS val + RNG-isolated pause/resume identity
    base_args = [
        "--config",
        "configs/navl_aw_jepa_8m.yaml",
        "--preset",
        "tiny",
        "--batch-size",
        "8",
        "--synthetic-steps",
        "400",
        "--val-fraction",
        "0.20",
        "--test-fraction",
        "0.15",
        "--purge-bars",
        "72",
        "--eval-every",
        "2",
        "--eval-batches",
        "2",
        "--seed",
        "13",
        "--cpu",
        "--no-compile",
    ]
    pre = run_preflight(
        build_parser().parse_args([*base_args, "--preflight", "--output-dir", str(tmp_path / "pf")])
    )
    assert pre["event"] == "preflight_passed"
    assert pre["cal_arb"] == 0.0
    assert pre["bfly_arb"] == 0.0
    assert set(pre["split_origins"].keys()) == {"train", "val", "test"}

    # Uninterrupted 4-step run with val evaluation at steps 2 & 4
    s_cont = run_training(
        build_parser().parse_args(
            [*base_args, "--max-steps", "4", "--output-dir", str(tmp_path / "c")]
        )
    )
    assert s_cont["last_val_loss"] is not None
    assert s_cont["test_metrics"] is not None

    # Paused after 2 steps (after val eval at step 2!) then resumed to step 4
    s_p1 = run_training(
        build_parser().parse_args(
            [
                *base_args,
                "--max-steps",
                "4",
                "--session-steps",
                "2",
                "--output-dir",
                str(tmp_path / "r"),
            ]
        )
    )
    assert s_p1["status"] == "paused_step_budget"
    s_p2 = run_training(
        build_parser().parse_args(
            [*base_args, "--max-steps", "4", "--resume", "--output-dir", str(tmp_path / "r")]
        )
    )
    assert s_p2["status"] == "completed"
    assert s_cont["last_loss"] == pytest.approx(s_p2["last_loss"], abs=1e-6)
    assert s_cont["last_val_loss"] == pytest.approx(s_p2["last_val_loss"], abs=1e-6)
