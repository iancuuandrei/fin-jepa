"""Safe, dry-run-first Databento US Equities (SPY / QQQ) OPRA + ITCH ETL compiler.

Usage:
1. Live penny cost dry-run (spends $0.00; verifies exact live Databento credit cost):
   python scripts/databento_equities_etl.py --symbols SPY QQQ \
     --start-date 2024-06-01 --end-date 2024-12-01 --live-api

2. Authorized download + month-by-month C++20 memmap compile (capped under $125 credit):
   python scripts/databento_equities_etl.py --symbols SPY QQQ \
     --start-date 2024-06-01 --end-date 2024-12-01 --max-budget-usd 115.0 \
     --raw-dir /content/tmp_db_raw \
     --output-root /content/drive/MyDrive/fin_jepa_state/shards_equities \
     --execute --confirm-budget
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
from datetime import date
from pathlib import Path
from typing import Any

from fin_jepa.data.databento_estimator import (
    DatabentoPullRequest,
    build_default_zero_dollar_plan,
    estimate_databento_plan,
)
from fin_jepa.data.databento_etl import compile_databento_dbn_files, download_databento_guarded
from fin_jepa.data.memmap_store import MemmapVolLiquidityStore


def _month_windows(start_date: str, end_date: str) -> list[tuple[str, str, str]]:
    """Split [start_date, end_date) into monthly (m_start, m_end, YYYY_MM) intervals."""
    cur = date.fromisoformat(start_date)
    stop = date.fromisoformat(end_date)
    if stop <= cur:
        raise ValueError("end_date must be strictly after start_date.")
    out: list[tuple[str, str, str]] = []
    while cur < stop:
        next_m = date(
            cur.year + (1 if cur.month == 12 else 0), 1 if cur.month == 12 else cur.month + 1, 1
        )
        m_end = min(next_m, stop)
        out.append((cur.isoformat(), m_end.isoformat(), f"{cur.year:04d}_{cur.month:02d}"))
        cur = m_end
    return out


def _plan_to_dict(plan: Any) -> dict[str, Any]:
    return {
        "live_verified": bool(plan.live_verified),
        "total_gb": round(float(plan.total_gb), 3),
        "total_usd": round(float(plan.total_usd), 2),
        "max_budget_usd": float(plan.max_budget_usd),
        "within_budget": bool(plan.within_budget),
        "lines": [
            {
                "dataset": ln.request.dataset,
                "schema": ln.request.schema,
                "symbols": list(ln.request.symbols),
                "start": ln.request.start_date,
                "end": ln.request.end_date,
                "daily_utc_window": list(ln.request.daily_utc_window)
                if ln.request.daily_utc_window
                else None,
                "gb": round(float(ln.estimated_gb), 3),
                "usd": round(float(ln.estimated_usd), 2),
                "source": ln.source,
            }
            for ln in plan.lines
        ],
    }


def run_equities_etl(args: argparse.Namespace) -> dict[str, Any]:
    symbols = tuple(s.strip().upper() for s in args.symbols)
    u_schema = str(getattr(args, "underlying_schema", "bbo-1s"))
    full_reqs = build_default_zero_dollar_plan(
        symbols=symbols,
        start_date=args.start_date,
        end_date=args.end_date,
        underlying_schema=u_schema,
        include_definitions=True,
    )
    plan = estimate_databento_plan(
        full_reqs,
        max_budget_usd=float(args.max_budget_usd),
        allow_live_api=bool(args.live_api or args.execute),
    )
    report: dict[str, Any] = {
        "mode": "execute" if args.execute else "dry_run",
        "symbols": list(symbols),
        "underlying_schema": u_schema,
        "start_date": args.start_date,
        "end_date": args.end_date,
        "cost_plan": _plan_to_dict(plan),
        "compiled_shards": [],
    }
    print(json.dumps({"event": "databento_cost_plan", **report["cost_plan"]}, indent=2), flush=True)

    if not args.execute:
        return report

    if not args.confirm_budget:
        raise PermissionError(
            "Pass --confirm-budget together with --execute ONLY after verifying the live USD cost."
        )
    if not plan.live_verified:
        raise RuntimeError(
            "DATABENTO_API_KEY env var and 'pip install databento' are required for --execute."
        )
    if not plan.within_budget:
        raise ValueError(
            f"Live Databento cost ${plan.total_usd:.2f} exceeds --max-budget-usd "
            f"${args.max_budget_usd:.2f}. Shorten --start-date / --end-date or "
            "reduce --symbols so it stays within your $125 free credit."
        )

    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    months = _month_windows(args.start_date, args.end_date)
    remaining_budget = float(args.max_budget_usd)

    for _, _, tag in months:
        for sym in symbols:
            shard = out_root / f"{sym.lower()}_{tag}"
            if (shard / "manifest.json").exists():
                MemmapVolLiquidityStore(shard).require_current()

    for m_start, m_end, tag in months:
        pending_syms = [
            sym
            for sym in symbols
            if not (out_root / f"{sym.lower()}_{tag}" / "manifest.json").exists()
        ]
        if not pending_syms:
            print(f"[databento] SKIP {tag} (all symbols already compiled)", flush=True)
            continue

        free_mb = shutil.disk_usage(raw_dir).free / (1024.0**2)
        if free_mb < 1536.0:
            raise RuntimeError(
                f"Low disk space in {raw_dir}: {free_mb:.1f} MB free (< 1536 MB). "
                "Enable --delete-raw-dbn or free space before continuing."
            )

        # OPRA publishes official T-1 start-of-day OI at ~06:30 ET (10:30-11:30 UTC), so pulling
        # 09:00-13:00 UTC per weekday captures 100% of daily OI at ~5% of full-day statistics cost!
        opra_parents = tuple(f"{s}.OPT" for s in pending_syms)
        month_reqs = (
            DatabentoPullRequest(
                dataset="OPRA.PILLAR",
                schema="cbbo-1m",
                symbols=opra_parents,
                start_date=m_start,
                end_date=m_end,
                stype_in="parent",
            ),
            DatabentoPullRequest(
                dataset="OPRA.PILLAR",
                schema="definition",
                symbols=opra_parents,
                start_date=m_start,
                end_date=m_end,
                stype_in="parent",
            ),
            DatabentoPullRequest(
                dataset="OPRA.PILLAR",
                schema="statistics",
                symbols=opra_parents,
                start_date=m_start,
                end_date=m_end,
                stype_in="parent",
                daily_utc_window=("09:00:00", "13:00:00"),
            ),
            DatabentoPullRequest(
                dataset="XNAS.ITCH",
                schema=u_schema,
                symbols=tuple(pending_syms),
                start_date=m_start,
                end_date=m_end,
                stype_in="raw_symbol",
            ),
        )
        receipt = download_databento_guarded(
            month_reqs,
            raw_dir=raw_dir,
            max_budget_usd=remaining_budget,
            execute=True,
            confirm_budget=True,
        )
        remaining_budget = max(0.0, remaining_budget - float(receipt.plan.total_usd))
        cbbo_files, def_files, stats_files, itch_files = receipt.files_by_request
        if not itch_files:
            continue
        cbbo_file = cbbo_files[0] if cbbo_files else None
        def_file = def_files[0] if def_files else None
        itch_file = itch_files[0]

        for sym in pending_syms:
            shard_name = f"{sym.lower()}_{tag}"
            shard_dir = out_root / shard_name
            print(f"[databento] Compiling {shard_name} ({m_start}..{m_end})...", flush=True)
            manifest = compile_databento_dbn_files(
                opra_cbbo_dbn=cbbo_file,
                opra_def_dbn=def_file,
                opra_stats_dbn=stats_files,
                itch_mbp_dbn=itch_file,
                output_dir=shard_dir,
                asset_id=sym,
                start_date=m_start,
                end_date=m_end,
                training_cutoff=m_end,
                oi_information_as_of=m_start,
                allow_empty=True,
            )
            if manifest is not None:
                report["compiled_shards"].append(shard_name)
                print(
                    f"[databento] DONE {shard_name}: "
                    f"valid_bars={manifest.valid_bars}/{manifest.n_steps}",
                    flush=True,
                )

        if args.delete_raw_dbn:
            for f in receipt.downloaded_files:
                f.unlink(missing_ok=True)
        gc.collect()

    print(json.dumps({"event": "databento_etl_complete", **report}, indent=2), flush=True)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Budget-guarded Databento US Equities (OPRA + ITCH) -> navl-memmap-v3 ETL"
    )
    parser.add_argument("--symbols", nargs="+", default=["SPY", "QQQ"])
    parser.add_argument("--start-date", default="2024-06-01")
    parser.add_argument("--end-date", default="2024-12-01")
    parser.add_argument(
        "--underlying-schema",
        default="bbo-1s",
        choices=["bbo-1s", "mbp-1"],
        help="XNAS.ITCH underlying schema (default bbo-1s: ~200x cheaper/smaller than mbp-1).",
    )
    parser.add_argument("--max-budget-usd", type=float, default=115.0)
    parser.add_argument("--raw-dir", default="data/raw_databento")
    parser.add_argument("--output-root", default="data/shards")
    parser.add_argument(
        "--live-api", action="store_true", help="Query exact live Databento USD cost."
    )
    parser.add_argument(
        "--execute", action="store_true", help="Actually download & compile shards."
    )
    parser.add_argument(
        "--confirm-budget",
        action="store_true",
        help="Explicit authorization confirming live USD cost <= --max-budget-usd.",
    )
    parser.add_argument(
        "--delete-raw-dbn",
        action="store_true",
        help="Delete raw .dbn.zst archives right after each month compiles cleanly.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    run_equities_etl(args)


if __name__ == "__main__":
    main()
