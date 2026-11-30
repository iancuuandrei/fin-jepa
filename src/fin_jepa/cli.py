"""Command-line interface for NAVL-AW-JEPA presets, smoke training, and $0 data planning."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader

from fin_jepa.data.crypto_etl import (
    are_crypto_downloads_complete,
    compile_crypto_memmap_from_files,
    download_binance_vision_daily,
    download_deribit_option_trades,
)
from fin_jepa.data.crypto_free import (
    BinanceArchiveSpec,
    build_binance_vision_urls,
    build_deribit_trade_plan,
)
from fin_jepa.data.databento_estimator import (
    build_default_zero_dollar_plan,
    estimate_databento_plan,
)
from fin_jepa.data.databento_etl import download_databento_guarded
from fin_jepa.data.synthetic import SyntheticVolLiquidityDataset
from fin_jepa.models.navl_aw_jepa import MODEL_PRESETS, NAVLAWJEPA, count_parameters
from fin_jepa.surface.no_arbitrage import static_arbitrage_diagnostics


def _cmd_inspect_presets(_args: argparse.Namespace) -> None:
    rows: list[dict[str, Any]] = []
    for name, cfg in MODEL_PRESETS.items():
        model = NAVLAWJEPA(cfg)
        trainable = count_parameters(model, trainable_only=True)
        total = count_parameters(model, trainable_only=False)
        rows.append(
            {
                "preset": name,
                "d_model": cfg.d_model,
                "d_lat": cfg.d_lat,
                "wno_layers": cfg.wno_layers,
                "ssm_layers": cfg.ssm_layers,
                "n_experts": cfg.n_experts,
                "trainable_params": trainable,
                "trainable_millions": round(trainable / 1e6, 3),
                "total_with_ema_millions": round(total / 1e6, 3),
            }
        )
    print(json.dumps(rows, indent=2))


def _cmd_smoke_train(args: argparse.Namespace) -> None:
    if args.preset not in MODEL_PRESETS:
        raise ValueError(f"Unknown preset {args.preset!r}. Choose from {list(MODEL_PRESETS)}.")
    torch.manual_seed(13)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    cfg = MODEL_PRESETS[args.preset]
    model = NAVLAWJEPA(cfg).to(device)
    ds = SyntheticVolLiquidityDataset(num_samples=32, context_steps=8, horizons=(1, 4, 15, 60))
    loader = DataLoader(ds, batch_size=8, shuffle=True)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=3e-4, weight_decay=1e-2
    )

    history: list[dict[str, float]] = []
    for step, batch in enumerate(loader):
        if step >= args.steps:
            break
        opt.zero_grad(set_to_none=True)
        out = model(
            batch["context_surface"].to(device),
            batch["context_micro"].to(device),
            batch["future_surface"].to(device),
            batch["future_micro"].to(device),
            surface_mask=batch["surface_mask"].to(device),
            future_liquidity_targets=batch["future_liquidity_targets"].to(device),
        )
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.update_ema()

        arb = static_arbitrage_diagnostics(
            out["w_fut_hat"],
            model.grid.k_tensor(device=device),
            model.grid.tau_tensor(device=device),
        )
        history.append(
            {
                "step": float(step),
                "loss": round(float(out["loss"].item()), 5),
                "transition_loss": round(float(out["transition_loss"].item()), 5),
                "reg_loss": round(float(out["reg_loss"].item()), 5),
                "surface_loss": round(float(out["surface_loss"].item()), 5),
                "cal_arb_viol": arb.calendar_violation_rate,
                "bfly_arb_viol": arb.butterfly_violation_rate,
                "min_csd_rate": round(float(out["critical_slowing_rate"].min().item()), 5),
            }
        )
    print(
        json.dumps(
            {
                "preset": args.preset,
                "device": str(device),
                "trainable_params": count_parameters(model, trainable_only=True),
                "history": history,
            },
            indent=2,
        )
    )


def _cmd_estimate_databento(args: argparse.Namespace) -> None:
    cfg_path = Path(args.config)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    db_cfg = raw["databento_plan"]
    reqs = build_default_zero_dollar_plan(
        symbols=tuple(db_cfg["symbols"]),
        start_date=str(db_cfg["start_date"]),
        end_date=str(db_cfg["end_date"]),
    )
    plan = estimate_databento_plan(
        reqs,
        max_budget_usd=float(db_cfg["max_budget_usd"]),
        allow_live_api=bool(args.live_api),
    )
    payload = {
        "live_verified": plan.live_verified,
        "within_budget": plan.within_budget,
        "max_budget_usd": plan.max_budget_usd,
        "total_gb": round(plan.total_gb, 3),
        "total_usd": round(plan.total_usd, 2),
        "lines": [
            {
                "dataset": line.request.dataset,
                "schema": line.request.schema,
                "symbols": list(line.request.symbols),
                "start_date": line.request.start_date,
                "end_date": line.request.end_date,
                "estimated_gb": round(line.estimated_gb, 3),
                "estimated_usd": round(line.estimated_usd, 2),
                "source": line.source,
            }
            for line in plan.lines
        ],
    }
    print(json.dumps(payload, indent=2))


def _cmd_plan_free_crypto(args: argparse.Namespace) -> None:
    from datetime import date, timedelta

    d0 = date.fromisoformat(args.start_date)
    d1 = d0 + timedelta(days=max(args.days - 1, 0))
    spec = BinanceArchiveSpec(start_date=d0.isoformat(), end_date=d1.isoformat())
    urls = build_binance_vision_urls(spec)
    deribit = build_deribit_trade_plan(start_date=d0.isoformat(), end_date=d1.isoformat())
    print(
        json.dumps(
            {
                "out_of_pocket_usd": 0.0,
                "binance_archive_count": len(urls),
                "binance_sample_urls": urls[:4],
                "deribit_plan": asdict(deribit),
            },
            indent=2,
        )
    )


def _cmd_build_crypto_memmap(args: argparse.Namespace) -> None:
    from datetime import UTC, datetime, timedelta

    binance_raw = args.binance_raw_dir or args.raw_dir
    data_types = ("aggTrades",) if args.skip_bookticker else ("aggTrades", "bookTicker")

    deribit_paths = download_deribit_option_trades(
        currency=args.currency,
        start_date=args.start_date,
        end_date=args.end_date,
        raw_dir=args.raw_dir,
        execute=bool(args.execute),
        max_minutes=args.max_minutes,
    )
    binance_paths = download_binance_vision_daily(
        symbol=args.symbol,
        data_types=data_types,
        start_date=args.start_date,
        end_date=args.end_date,
        raw_dir=binance_raw,
        ledger_dir=args.raw_dir,
        execute=bool(args.execute),
        max_minutes=args.max_minutes,
    )
    if not args.execute:
        print(
            json.dumps(
                {
                    "mode": "dry_run",
                    "out_of_pocket_usd": 0.0,
                    "deribit_files": [str(p) for p in deribit_paths],
                    "binance_aggtrades_files": [str(p) for p in binance_paths["aggTrades"]],
                    "binance_bookticker_files": [
                        str(p) for p in binance_paths.get("bookTicker", [])
                    ],
                    "hint": "Pass --execute to download $0 archives and build C++20 memmap.",
                },
                indent=2,
            )
        )
        return

    complete, stats = are_crypto_downloads_complete(
        currency=args.currency,
        symbol=args.symbol,
        start_date=args.start_date,
        end_date=args.end_date,
        raw_dir=args.raw_dir,
        binance_raw_dir=binance_raw,
        data_types=data_types,
    )
    if not complete:
        print(
            json.dumps(
                {
                    "mode": "paused_download",
                    "message": (
                        "Download paused before all days finished; manifest.json NOT written so "
                        "re-running will resume remaining days cleanly."
                    ),
                    **stats,
                },
                indent=2,
            )
        )
        return

    existing_agg = [p for p in binance_paths["aggTrades"] if p.exists()]
    if not existing_agg:
        print(
            json.dumps(
                {
                    "mode": "skipped_empty_range",
                    "message": "No Binance aggTrades files exist for this range (all 404).",
                },
                indent=2,
            )
        )
        return

    dt0 = datetime.fromisoformat(f"{args.start_date}T00:00:00").replace(tzinfo=UTC)
    dt1 = datetime.fromisoformat(f"{args.end_date}T00:00:00").replace(tzinfo=UTC) + timedelta(
        days=1
    )
    manifest = compile_crypto_memmap_from_files(
        deribit_jsonl_paths=deribit_paths,
        agg_zip_paths=existing_agg,
        book_ticker_zip_paths=[p for p in binance_paths.get("bookTicker", []) if p.exists()],
        start_ts_ms=int(dt0.timestamp() * 1000),
        end_ts_ms=int(dt1.timestamp() * 1000),
        output_dir=args.output_dir,
        bar_minutes=int(args.bar_minutes),
        training_cutoff=args.end_date,
        asset_id=args.currency.upper(),
    )

    if args.delete_raw_binance:
        for paths_list in binance_paths.values():
            for zp in paths_list:
                zp.unlink(missing_ok=True)

    print(json.dumps({"mode": "compiled", "manifest": asdict(manifest)}, indent=2))


def _cmd_pull_databento(args: argparse.Namespace) -> None:
    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    db_cfg = raw["databento_plan"]
    reqs = build_default_zero_dollar_plan(
        symbols=tuple(db_cfg["symbols"]),
        start_date=str(db_cfg["start_date"]),
        end_date=str(db_cfg["end_date"]),
    )
    receipt = download_databento_guarded(
        reqs,
        raw_dir=args.raw_dir,
        max_budget_usd=float(db_cfg["max_budget_usd"]),
        execute=bool(args.execute),
        confirm_budget=bool(args.confirm_budget),
    )
    print(
        json.dumps(
            {
                "executed": receipt.executed,
                "within_budget": receipt.plan.within_budget,
                "live_verified": receipt.plan.live_verified,
                "total_gb": round(receipt.plan.total_gb, 3),
                "total_usd": round(receipt.plan.total_usd, 2),
                "max_budget_usd": receipt.plan.max_budget_usd,
                "files": [str(p) for p in receipt.downloaded_files],
            },
            indent=2,
        )
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="fin-jepa", description="NAVL-AW-JEPA research CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser(
        "inspect-presets", help="Print parameter counts for all scaling presets."
    )
    p_inspect.set_defaults(func=_cmd_inspect_presets)

    p_smoke = sub.add_parser("smoke-train", help="Run synthetic smoke training & arbitrage audit.")
    p_smoke.add_argument("--preset", default="tiny", choices=list(MODEL_PRESETS))
    p_smoke.add_argument("--steps", type=int, default=3)
    p_smoke.add_argument("--cpu", action="store_true")
    p_smoke.set_defaults(func=_cmd_smoke_train)

    p_db = sub.add_parser("estimate-databento", help="Dry-run Databento $0 credit cost estimator.")
    p_db.add_argument("--config", default="configs/navl_aw_jepa_8m.yaml")
    p_db.add_argument(
        "--live-api",
        action="store_true",
        help="Call Databento metadata API using DATABENTO_API_KEY (metadata is free).",
    )
    p_db.set_defaults(func=_cmd_estimate_databento)

    p_crypto = sub.add_parser("plan-free-crypto", help="Preview $0 Deribit + Binance archive plan.")
    p_crypto.add_argument("--start-date", default="2024-01-01")
    p_crypto.add_argument("--days", type=int, default=30)
    p_crypto.set_defaults(func=_cmd_plan_free_crypto)

    p_build_crypto = sub.add_parser(
        "build-crypto-memmap",
        help="Download ($0) Deribit + Binance Vision and compile C++20 memmap shard.",
    )
    p_build_crypto.add_argument("--currency", default="BTC")
    p_build_crypto.add_argument("--symbol", default="BTCUSDT")
    p_build_crypto.add_argument("--start-date", default="2024-01-01")
    p_build_crypto.add_argument("--end-date", default="2024-01-03")
    p_build_crypto.add_argument("--bar-minutes", type=int, default=5)
    p_build_crypto.add_argument("--raw-dir", default="data/raw")
    p_build_crypto.add_argument(
        "--binance-raw-dir",
        default=None,
        help="Optional fast local scratch dir (e.g. /content/tmp_raw) for large Binance ZIPs.",
    )
    p_build_crypto.add_argument("--output-dir", default="data/processed/btc_shard")
    p_build_crypto.add_argument("--max-minutes", type=float, default=None)
    p_build_crypto.add_argument(
        "--skip-bookticker",
        action="store_true",
        help="Skip bookTicker downloads (use causal aggTrades trade-bounce spread fallback).",
    )
    p_build_crypto.add_argument(
        "--delete-raw-binance",
        action="store_true",
        help="Remove raw Binance ZIPs immediately after compilation to save Drive quota.",
    )
    p_build_crypto.add_argument("--execute", action="store_true")
    p_build_crypto.set_defaults(func=_cmd_build_crypto_memmap)

    p_pull_db = sub.add_parser(
        "pull-databento",
        help="Budget-capped ($120) Databento OPRA + ITCH download (dry-run by default).",
    )
    p_pull_db.add_argument("--config", default="configs/navl_aw_jepa_8m.yaml")
    p_pull_db.add_argument("--raw-dir", default="data/raw")
    p_pull_db.add_argument("--execute", action="store_true")
    p_pull_db.add_argument("--confirm-budget", action="store_true")
    p_pull_db.set_defaults(func=_cmd_pull_databento)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
