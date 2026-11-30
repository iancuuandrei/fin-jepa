# Archived Benchmark Results

Each subdirectory stores the self-contained JSON, Markdown, and LaTeX outputs emitted by `scripts/evaluate_benchmark.py` on strictly purged chronological out-of-sample test splits.

| Directory | Dataset & Split | Sweep Config | Status |
|---|---|---|---|
| [`v1_btc2024/`](v1_btc2024/) | BTC 2024 (12 Deribit + Binance monthly shards, 17 models) | [`configs/legacy_v1/ablation_queue_8m.yaml`](../configs/legacy_v1/ablation_queue_8m.yaml) | Complete (archived baseline) |
| `v2_crypto_btc_eth/` | BTC + ETH 2024-01 through 2025-06 (36 shards, 11 jobs) | [`configs/v2_queue_8m.yaml`](../configs/v2_queue_8m.yaml) | Running |
| `v2_equities_spy_qqq/` | SPY + QQQ 2024-08 through 2024-11 RTH (8 OPRA + ITCH shards, 11 jobs) | [`configs/v2_queue_equities_8m.yaml`](../configs/v2_queue_equities_8m.yaml) | Shards compiled; training queued |
