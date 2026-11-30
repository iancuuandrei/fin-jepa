"""Zero-cost ($0, no credit card) Deribit public trades & Binance Vision archive planners."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, timedelta

BINANCE_VISION_BASE = "https://data.binance.vision/data/futures/um/daily"
DERIBIT_HISTORY_ENDPOINT = (
    "https://history.deribit.com/api/v2/public/get_last_trades_by_currency_and_time"
)


@dataclass(frozen=True, slots=True)
class BinanceArchiveSpec:
    """Manifest specification for free data.binance.vision USD-M futures archives."""

    symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT")
    data_types: tuple[str, ...] = ("aggTrades", "bookTicker", "liquidationSnapshot")
    start_date: str = "2024-01-01"
    end_date: str = "2024-01-31"


@dataclass(frozen=True, slots=True)
class DeribitQueryPlan:
    """Paginated free public REST query specification for Deribit BTC/ETH option trades."""

    currencies: tuple[str, ...]
    start_timestamp_ms: int
    end_timestamp_ms: int
    endpoint: str
    chunk_hours: int
    total_chunks: int


def build_binance_vision_urls(spec: BinanceArchiveSpec) -> list[str]:
    """Generate exact checksum-verifiable daily archive URLs (dry-run, zero network calls)."""
    d0 = date.fromisoformat(spec.start_date)
    d1 = date.fromisoformat(spec.end_date)
    if d1 < d0:
        raise ValueError("end_date must be on or after start_date.")

    urls: list[str] = []
    cur = d0
    while cur <= d1:
        day_str = cur.isoformat()
        for sym in spec.symbols:
            for dtype in spec.data_types:
                urls.append(f"{BINANCE_VISION_BASE}/{dtype}/{sym}/{sym}-{dtype}-{day_str}.zip")
        cur += timedelta(days=1)
    return urls


def build_deribit_trade_plan(
    *,
    currencies: tuple[str, ...] = ("BTC", "ETH"),
    start_date: str = "2024-01-01",
    end_date: str = "2024-01-31",
    chunk_hours: int = 6,
) -> DeribitQueryPlan:
    """Plan deterministic paginated chunks for free Deribit historical option trades."""
    from datetime import datetime

    dt0 = datetime.fromisoformat(f"{start_date}T00:00:00").replace(tzinfo=UTC)
    dt1 = datetime.fromisoformat(f"{end_date}T23:59:59").replace(tzinfo=UTC)
    if dt1 <= dt0:
        raise ValueError("end_date must be after start_date.")
    total_hours = (dt1 - dt0).total_seconds() / 3600.0
    chunks_per_currency = max(1, int(total_hours // chunk_hours) + 1)
    return DeribitQueryPlan(
        currencies=currencies,
        start_timestamp_ms=int(dt0.timestamp() * 1000),
        end_timestamp_ms=int(dt1.timestamp() * 1000),
        endpoint=DERIBIT_HISTORY_ENDPOINT,
        chunk_hours=chunk_hours,
        total_chunks=chunks_per_currency * len(currencies),
    )
