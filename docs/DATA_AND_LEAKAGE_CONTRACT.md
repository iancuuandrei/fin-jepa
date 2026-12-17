# Data Architecture, Cost Ceiling & Point-in-Time Leakage Contract

> **Empirical Hygiene & Fault-Tolerance Specification for `fin-jepa`**  
> Defines the zero-dollar dual-market ingestion architecture, real-world exchange quirk mitigations, Three-Clock causality guarantees, Purged Walk-Forward splits, and atomic pause/resume contracts.

---

## 1. Zero-Dollar Dual-Market Data Architecture

To evaluate cross-market behavior across both **24/7 crypto derivatives** and **US equity index microstructure** at **USD 0 out-of-pocket cost**, `fin-jepa` supports two independent, symmetrically compiled ingestion pipelines:

| Track | Source | Granularity & Schemas | Out-of-Pocket Cost | Role |
|---|---|---|---|---|
| **24/7 Crypto Options + Signed GEX** | Deribit `history.deribit.com` | 2020–2026 BTC/ETH option trades (exact trade IV, strike, expiry, index price, **explicit taker aggressor side**) | **USD 0.00** *(no card)* | Primary 24/7 volatility surface & strictly causal signed Dealer GEX flow. |
| **24/7 Crypto Underlying Microstructure** | `data.binance.vision` | 2020–2026 `BTCUSDT`/`ETHUSDT` USD-M perpetual `aggTrades` (and optional `bookTicker`) | **USD 0.00** *(no card)* | Aligned 32-sub-step returns, signed OFI, effective spreads, RV & Kyle–Obizhaeva activity. |
| **US Intraday Options + Prior-Day OI** | Databento `OPRA.PILLAR` | `cbbo-1m` + `definition` + morning `09:00–13:00 UTC` `statistics` for `SPY, QQQ` (`2024-08-01` to `2024-12-01`) | **USD 0.00** *(verified USD 109.37 inside USD 125 starter credit; hard USD 115 cap)* | Institutional equity 0DTE + full-surface cross-market validation. |
| **US Underlying Microstructure** | Databento `XNAS.ITCH` | `bbo-1s` aligned to OPRA nanosecond timestamps (~200x smaller than `mbp-1`) | **USD 0.00** *(included in the same USD 109.37 pull)* | Equity top-of-book spreads, depth imbalance, OFI & RV. |

### Hard Databento Cost-Safety Gate

[`fin_jepa.data.databento_etl.download_databento_guarded`](../src/fin_jepa/data/databento_etl.py) **never** initiates a credit-consuming download unless all three conditions hold simultaneously:
1. Live `client.metadata.get_cost(...)` runs first (metadata queries are free) and prints exact uncompressed bytes and USD cost;
2. Live verified cost satisfies `estimated_usd <= max_budget_usd` (default `USD 115.00` in [`configs/navl_aw_jepa_8m.yaml`](../configs/navl_aw_jepa_8m.yaml), preserving safety margin inside Databento's USD 125 starter credit);
3. Caller explicitly passes both `--execute` and `--confirm-budget`.

---

## 2. Preemptive Mitigations for Real-World Exchange & Cloud Quirks

Real historical market feeds routinely break naive academic scripts. Every known failure mode below is mitigated in production code and covered by automated adversarial tests in [`tests/test_preemptive_hardening.py`](../tests/test_preemptive_hardening.py):

| Real-World Failure Mode | Root Cause | Hardened Mitigation in `fin-jepa` |
|---|---|---|
| **Binance `bookTicker` 404s after ~April 2024** | Binance Vision discontinued daily USD-M `bookTicker` archives around March/April 2024 (~200–300 MB/day compressed, ~500M rows/mo prior to that). | `--skip-bookticker` (default in Notebook 01) and automatic 404 fallback compute **causal trade-bounce effective spread** and **trade-flow imbalance** directly from `aggTrades`, ensuring 100% consistent spread definitions across all 12 months and 10x faster ETL. |
| **2025 Microsecond Timestamps** | Binance transitioned archive timestamps from 13-digit milliseconds to 16-digit microseconds in 2025. | `normalize_timestamps_to_ms` auto-detects seconds, milliseconds, microseconds, and nanoseconds on every chunk before bucketing. |
| **Deribit `10028` Rate Limits & Same-ms Pagination** | Deribit can return HTTP 200 with JSON-RPC `{"error": {"code": 10028}}`, and busy milliseconds contain multiple option trades. | `_fetch_deribit_json_rpc` retries JSON-RPC rate-limit errors with exponential backoff + jitter; cursor advances inclusively (`last_ts`, only bumping `+1` if stuck) with exact `trade_id` deduplication. |
| **Outages, Halts, Equity Nights, Weekends & Holidays** | Forward-filling across closed sessions or exchange outages creates fake flat zero-return bars that poison training. | Every shard stores `valid_bar_mask.bin` (`1` iff real underlying trades/quotes occurred); `GPUResidentVolLiquidityBatcher` restricts sampling strictly to origins where **all** bars in `[o, o + context_steps + max_horizon)` are active and contiguous. Empty equity holidays return `None` cleanly (`allow_empty=True`). |
| **Free Colab 12.7 GB RAM OOM & 15 GB Drive Quota** | Loading 30 days of raw Binance CSVs via `pd.concat` OOMs Colab; storing raw ZIPs on Drive exhausts free quota. | True generator streaming (`chunksize=400_000`) + C-speed `np.bincount` keeps peak RAM **`<250 MB`**; temporary Binance ZIPs download to ephemeral `/content/tmp_binance_raw` and delete immediately after shard compilation (`--delete-raw-binance`). |
| **Corrupt/Empty ZIPs, Crossed Quotes, Bad Prints, `null` JSON** | Real feeds contain 0-byte CSVs, `ask < bid`, `"price": null`, and bogus prints (e.g. `IV = 99999%`) that overflow `float16` (`>65,504`). | CRC verification (`zipfile.testzip()`), crossed-quote filtering, `_safe_float` sanitization, IV bounds (`[0.5%, 500%]`), and physical clamping before `MemmapVolLiquidityStore.write` (which fails closed on any non-finite value). |

---

## 3. Three-Clock Point-in-Time Causality Contract

Every compiled memmap shard (`manifest.json`) enforces three explicit causality clocks:

1. **`training_cutoff`:** Latest calendar date permitted for parameter optimization, hyperparameter tuning, or model selection.
2. **`market_information_as_of`:** Exact UTC timestamp of the latest quote/trade entering the shard.
3. **`oi_information_as_of`:** Strictly **prior-day ($`T - 1`$)** published Open Interest for US OPRA (never intraday closing OI!); for Deribit, strictly causal exponentially decayed taker-flow dealer inventory.

### Zero Intra-Shard Normalization Leakage

Traditional ETL pipelines normalize features using full-file `mean`, `std`, or `median`—silently leaking late-month volatility shocks into early-month features—and use `bfill()` on leading missing prices. `fin-jepa` **strictly forbids** both:
- All sub-bar mid-prices and spreads carry forward strictly causally (`ffill`) until the next quote while log-return lookbacks are capped at `max_gap_steps = sub_steps` (`1` bar, resetting log-returns to `0.0` across longer outage/overnight gaps); bars with zero trades are marked `0` in `valid_bar_mask` and excluded from all contiguous 68-bar origins.
- All microstructure scalers use **causal exponential moving averages** (`causal_ema_abs_scale`, `causal_ema_zscore`) where bar $`t`$ depends strictly on bars $`0 \dots t`$.
- Verified directly by [`test_strictly_causal_normalization_has_zero_future_leakage`](../tests/test_preemptive_hardening.py): injecting a 100x flash crash into bars `[40..79]` leaves bars `[0..39]` **bit-for-bit identical**.

---

## 4. Multi-Shard Segment Isolation & Global Wall-Clock Purged Splits

When concatenating multiple monthly and multi-asset shards (e.g., 12 months of BTC + 12 months of ETH) inside [`GPUResidentVolLiquidityBatcher.from_memmaps`](../src/fin_jepa/data/memmap_store.py):

1. **Zero Cross-Asset / Cross-Gap Windows:** Contiguous months of the *same* `asset_id` (`|start_ts_ms[i] - end_ts_ms[i-1]| <= 1.5 * bar_ms`) share a `segment_id` and stitch seamlessly; any asset switch (`BTC -> ETH`) or missing-time gap increments `segment_id`, guaranteeing no sampled window ever bridges across distinct regimes or assets.
2. **Global Wall-Clock Purged Walk-Forward Splits:** Splitting multi-asset concatenated arrays by raw row index leaks contemporaneous future dates across assets (e.g., training on BTC Dec while testing on ETH Sep). Instead, [`build_purged_walkforward_splits`](../src/fin_jepa/data/memmap_store.py) partitions origins by **global wall-clock timestamp** across all assets simultaneously, enforcing a mandatory purge gap of at least $`\max(\text{purge\_bars},\; T_{\mathrm{ctx}} + \max(H))`$ bars (default `96` bars = 8 hours) so that for every training origin $`o_{\mathrm{tr}}`$ and every validation origin $`o_{\mathrm{val}}`$:

```math
t_{\mathrm{end}}(o_{\mathrm{tr}}) = t(o_{\mathrm{tr}} + T_{\mathrm{ctx}} + \max(H) - 1) \;<\; t(o_{\mathrm{val}})
```

Train, Validation, and Test batchers share the exact same GPU VRAM tensors via zero-copy origin-index views (`with_origins`), eliminating VRAM duplication.

### Walk-Forward Expanding Protocol & Statistical Inference

- **US Equity Splits (`SPY + QQQ`, separate 9-model v3 liquidity study):** DST-aware US Regular Trading Hours (`09:30–16:00 ET`, `78` bars/day, `19,656` bars/year; `6,594` bars/asset after removing 36 post-early-close Nov 29 bars) compacted with exact per-bar `bar_timestamps_ms.bin` (`9,656` train / `1,824` val / `1,306` test origins with 96-bar purge). The 9 v3 equities runs (`micro_only`, `B = 512`, `1,000` steps) evaluate validation-MSE checkpoints (`best.pt`, audited every 100 steps) exhaustively across all `1,306` test origins.
- **Crypto Splits (`BTC + ETH`, primary 49-model benchmark):** Chronological purged splits across 36 monthly shards (Jan 1, 2024–Jun 30, 2025; `288` bars/day, `105,120` bars/year; `235,910` train / `47,030` val / `31,480` test origins with 96-bar / 8-hour purge). Exploratory validation uses `--validation-only` and `--eval-split val` (`2,048` windows); final test evaluation uses `--strict-paper --eval-split test` on `4,096` evenly strided chronological test windows evaluating final step-3,750 checkpoints (`*.resume.pt` via `--prefer-final`).
- **Hypothesis Testing:** C++20 4-fold chronologically stratified moving-block bootstrap (`10,000` replicates, block length `b = 15` sampled windows $\approx 57.6$ bars $\approx 4.8$ hours on `4,096` UTC-interleaved BTC+ETH test windows) with per-metric Holm–Bonferroni multiple-comparison correction across `48` comparators against the pre-specified single primary checkpoint (`High → Low` Seed 29).

---

## 5. Fault-Tolerant Pause/Resume & Checkpoint Integrity Contract

1. **Atomic Writes Everywhere:** All JSON ledgers, binary memmap arrays, `manifest.json` (written **last**), and PyTorch `.resume.pt` / `.best.pt` checkpoints use sibling temp files + `flush()` + `os.fsync()` + `os.replace()`.
2. **Fail-Closed Verification:** Every checkpoint writes a SHA-256 `.receipt.json` and embeds the canonical SHA-256 of the `ModelConfig`. Corrupted files raise `CheckpointDigestMismatchError`; mismatched configs raise `ConfigMismatchError`. Note that SHA-256 receipts guarantee **artifact integrity** (preventing corruption or silent swaps), while workflow separation (`--validation-only`, `--eval-split val` vs. `--eval-split test`) prevents premature test-set access.
3. **Bit-Close Pause/Resume Equivalence:** Every checkpoint captures Python `random`, NumPy, PyTorch CPU/CUDA, and batcher `torch.Generator` states + optimizer moments + EMA target weights. Verified in [`tests/test_resilience_and_resume.py`](../tests/test_resilience_and_resume.py) and [`tests/test_preemptive_hardening.py`](../tests/test_preemptive_hardening.py) (`atol=1e-6`).
4. **Colab Credit Protection:** `PauseSignalGuard` catches `SIGINT`/`SIGTERM`, `--max-minutes` and `--session-steps` exit cleanly before preemption, a NaN circuit breaker (`--max-consecutive-nan 5`) stops diverged runs immediately, and Notebook 02 executes `os.sync()` + `drive.flush_and_unmount()` prior to `google.colab.runtime.unassign()`.
