"""End-to-end offline tests for Deribit+Binance & OPRA+ITCH C++20 ETL -> Memmap -> NAVL-AW-JEPA."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from fin_jepa.data.crypto_etl import compile_crypto_memmap_shard, parse_deribit_instrument
from fin_jepa.data.databento_estimator import build_default_zero_dollar_plan
from fin_jepa.data.databento_etl import compile_opra_frames_to_memmap, download_databento_guarded
from fin_jepa.data.memmap_store import GPUResidentVolLiquidityBatcher, MemmapVolLiquidityStore
from fin_jepa.models.navl_aw_jepa import MODEL_PRESETS, NAVLAWJEPA
from fin_jepa.surface.no_arbitrage import bs_greeks, static_arbitrage_diagnostics


def test_parse_deribit_instrument_handles_single_and_double_digit_days() -> None:
    c1 = parse_deribit_instrument("BTC-5JAN24-45000-C")
    assert c1 is not None
    assert c1.currency == "BTC"
    assert c1.strike == 45000.0
    assert c1.is_call is True

    p2 = parse_deribit_instrument("ETH-27DEC24-3200-P")
    assert p2 is not None
    assert p2.currency == "ETH"
    assert p2.strike == 3200.0
    assert p2.is_call is False

    # Perpetuals and futures must return None
    assert parse_deribit_instrument("BTC-PERPETUAL") is None
    assert parse_deribit_instrument("BTC-27DEC24") is None


def test_crypto_etl_to_memmap_to_navl_aw_jepa_training_step(tmp_path: Path) -> None:
    """Compile Deribit + Binance fixtures via C++20 into memmap and train NAVL-AW-JEPA."""
    start_dt = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)
    start_ms = int(start_dt.timestamp() * 1000)
    bar_minutes = 5
    n_steps = 80
    bar_ms = bar_minutes * 60 * 1000
    end_ms = start_ms + n_steps * bar_ms

    rng = np.random.default_rng(13)
    # Build synthetic Binance aggTrades & bookTicker spanning all 80 bars
    n_ticks = n_steps * 40
    tick_ts = np.linspace(start_ms, end_ms - 1000, n_ticks, dtype=np.int64)
    spot_path = 42_000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.0004, size=n_ticks)))
    agg_df = pd.DataFrame(
        {
            "transact_time": tick_ts,
            "price": spot_path,
            "quantity": rng.uniform(0.05, 2.0, size=n_ticks),
            "is_buyer_maker": rng.choice([True, False], size=n_ticks),
        }
    )
    bt_df = pd.DataFrame(
        {
            "transaction_time": tick_ts,
            "best_bid_price": spot_path * (1.0 - 1e-4),
            "best_bid_qty": rng.uniform(1.0, 10.0, size=n_ticks),
            "best_ask_price": spot_path * (1.0 + 1e-4),
            "best_ask_qty": rng.uniform(1.0, 10.0, size=n_ticks),
        }
    )

    # Build Deribit option trades across strikes/expiries (including missing-IV rows for C++ solver)
    expiries = ["5JAN24", "12JAN24", "26JAN24", "29MAR24"]
    strikes = [38000, 40000, 42000, 44000, 46000]
    deribit_trades = []
    for t in range(n_steps):
        ts_bar = start_ms + t * bar_ms + 5000
        spot_val = float(spot_path[min(t * 40, n_ticks - 1)])
        for idx_e, exp in enumerate(expiries):
            for idx_k, stk in enumerate(strikes):
                cp = "C" if stk >= 42000 else "P"
                inst = f"BTC-{exp}-{stk}-{cp}"
                parsed = parse_deribit_instrument(inst)
                assert parsed is not None
                tau_yr = (parsed.expiry_ts_ms - ts_bar) / (365.0 * 86_400_000.0)
                iv_pct = 55.0 + 10.0 * abs(np.log(stk / spot_val))
                px_usd = float(
                    bs_greeks(
                        torch.tensor([spot_val], dtype=torch.float64),
                        torch.tensor([float(stk)], dtype=torch.float64),
                        torch.tensor([tau_yr], dtype=torch.float64),
                        torch.tensor([iv_pct / 100.0], dtype=torch.float64),
                        is_call=torch.tensor([cp == "C"]),
                    )["price"].item()
                )
                # Deliberately omit IV on every 5th trade to exercise C++20 bs_implied_vol_fast
                rec_iv = None if (t + idx_e + idx_k) % 5 == 0 else iv_pct
                deribit_trades.append(
                    {
                        "timestamp": ts_bar,
                        "instrument_name": inst,
                        "direction": "buy",  # taker buys -> dealer short gamma (negative GEX)
                        "amount": 2.5,
                        "price": px_usd / spot_val,
                        "iv": rec_iv,
                        "index_price": spot_val,
                    }
                )

    manifest = compile_crypto_memmap_shard(
        deribit_trades=deribit_trades,
        agg_trades_df=agg_df,
        book_ticker_df=bt_df,
        start_ts_ms=start_ms,
        end_ts_ms=end_ms,
        output_dir=tmp_path / "btc_shard",
        bar_minutes=bar_minutes,
        sub_steps=32,
        training_cutoff="2024-01-01",
    )
    assert manifest.n_steps == n_steps

    store = MemmapVolLiquidityStore(tmp_path / "btc_shard")
    _, surfaces, obs_mask, _, _, _ = store.open_arrays(verify_checksums=True)
    assert float(obs_mask.sum()) > 0.0
    # Taker buys -> dealer short gamma -> channel 2 (signed GEX) should be strictly negative
    assert float(surfaces[:, 2][obs_mask > 0].mean()) < 0.0

    # Train 2 live steps of NAVL-AW-JEPA directly on the compiled memmap shard
    batcher = GPUResidentVolLiquidityBatcher.from_memmap(
        store, context_steps=8, horizons=(1, 4, 15, 60), verify_checksums=True
    )
    model = NAVLAWJEPA(MODEL_PRESETS["tiny"])
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    for _ in range(2):
        batch = batcher.sample_batch(batch_size=8)
        opt.zero_grad(set_to_none=True)
        out = model(
            batch["context_surface"],
            batch["context_micro"],
            batch["future_surface"],
            batch["future_micro"],
            surface_mask=batch["surface_mask"],
            future_liquidity_targets=batch["future_liquidity_targets"],
        )
        assert torch.isfinite(out["loss"])
        arb = static_arbitrage_diagnostics(
            out["w_fut_hat"], model.grid.k_tensor(), model.grid.tau_tensor()
        )
        assert arb.calendar_violation_rate == 0.0
        assert arb.butterfly_violation_rate == 0.0
        out["loss"].backward()
        opt.step()
        model.update_ema()


def test_opra_itch_etl_to_memmap_and_databento_hard_guards(tmp_path: Path) -> None:
    # 1. Verify hard dry-run / confirm_budget guards
    reqs = build_default_zero_dollar_plan(
        symbols=("SPY", "QQQ"), start_date="2024-01-02", end_date="2024-03-29"
    )
    dry = download_databento_guarded(reqs, raw_dir=tmp_path, execute=False)
    assert dry.executed is False
    assert dry.downloaded_files == ()

    with pytest.raises(PermissionError, match="confirm_budget=True"):
        download_databento_guarded(reqs, raw_dir=tmp_path, execute=True, confirm_budget=False)

    # 2. Verify OPRA + T-1 prior-day OI + ITCH compilation into memmap
    start_ns = int(datetime(2024, 3, 28, 13, 30, 0, tzinfo=UTC).timestamp() * 1e9)
    n_steps = 76
    bar_ns = 5 * 60 * 1_000_000_000
    n_ticks = n_steps * 40
    ts_ns = np.linspace(start_ns, start_ns + n_steps * bar_ns - 10_000_000, n_ticks, dtype=np.int64)
    rng = np.random.default_rng(7)
    spot = 520.0 * np.exp(np.cumsum(rng.normal(0.0, 0.0002, size=n_ticks)))

    underlying_df = pd.DataFrame(
        {
            "timestamp_ns": ts_ns,
            "bid": spot - 0.02,
            "ask": spot + 0.02,
            "bid_qty": rng.uniform(50.0, 500.0, size=n_ticks),
            "ask_qty": rng.uniform(50.0, 500.0, size=n_ticks),
            "signed_ofi": rng.normal(0.0, 100.0, size=n_ticks),
            "dollar_vol": rng.uniform(1e4, 1e5, size=n_ticks),
        }
    )

    opra_rows = []
    oi_rows = []
    for d_exp in (2, 14, 45):
        exp_ns = start_ns + int(d_exp * 86_400 * 1e9)
        for stk in (490.0, 520.0, 545.0):
            sym = f"SPY_{d_exp}_{int(stk)}_C"
            oi_rows.append({"symbol": sym, "signed_oi": 150.0})
            for t in range(0, n_steps, 2):
                cur_ns = start_ns + t * bar_ns + 1_000_000
                s_val = float(spot[min(t * 40, n_ticks - 1)])
                tau_yr = (exp_ns - cur_ns) / (365.0 * 86_400.0 * 1e9)
                px = float(
                    bs_greeks(
                        torch.tensor([s_val], dtype=torch.float64),
                        torch.tensor([stk], dtype=torch.float64),
                        torch.tensor([tau_yr], dtype=torch.float64),
                        torch.tensor([0.18], dtype=torch.float64),
                    )["price"].item()
                )
                opra_rows.append(
                    {
                        "timestamp_ns": cur_ns,
                        "symbol": sym,
                        "strike": stk,
                        "expiry_ns": exp_ns,
                        "is_call": 1,
                        "bid": max(px - 0.03, 0.01),
                        "ask": px + 0.03,
                        "spot": s_val,
                    }
                )

    manifest = compile_opra_frames_to_memmap(
        opra_df=pd.DataFrame(opra_rows),
        prior_day_oi_df=pd.DataFrame(oi_rows),
        underlying_df=underlying_df,
        output_dir=tmp_path / "spy_opra_shard",
        training_cutoff="2024-03-28",
        oi_information_as_of="2024-03-27",
    )
    assert manifest.n_steps == n_steps
    assert manifest.oi_information_as_of == "2024-03-27"
    store = MemmapVolLiquidityStore(tmp_path / "spy_opra_shard")
    batcher = GPUResidentVolLiquidityBatcher.from_memmap(
        store, context_steps=8, horizons=(1, 4, 15, 60), verify_checksums=True
    )
    b = batcher.sample_batch(4)
    assert b["context_surface"].shape == (4, 8, 4, 16, 12)
