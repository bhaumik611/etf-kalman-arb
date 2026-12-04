from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

import polars as pl

STANDARD_COLUMNS = ["timestamp", "symbol", "price", "bid", "ask", "spread", "session_date", "regime", "is_trade"]


def _normalize_frame(df: pl.DataFrame, default_regime: str = "real") -> pl.DataFrame:
    out = df.with_columns(
        pl.col("timestamp").cast(pl.Datetime("ms")),
        pl.col("symbol").cast(pl.String),
        pl.col("price").cast(pl.Float64),
        pl.col("bid").cast(pl.Float64),
        pl.col("ask").cast(pl.Float64),
    )
    if "spread" not in out.columns:
        out = out.with_columns((pl.col("ask") - pl.col("bid")).alias("spread"))
    if "session_date" not in out.columns:
        out = out.with_columns(pl.col("timestamp").dt.date().alias("session_date"))
    if "regime" not in out.columns:
        out = out.with_columns(pl.lit(default_regime).alias("regime"))
    if "is_trade" not in out.columns:
        out = out.with_columns(pl.lit(True).alias("is_trade"))
    else:
        out = out.with_columns(pl.col("is_trade").cast(pl.Boolean))
    return out.select(STANDARD_COLUMNS).sort(["timestamp", "symbol"])


def load_ticks_parquet(path: str | Path) -> pl.DataFrame:
    return _normalize_frame(pl.read_parquet(path))


def load_databento_parquet(path: str | Path, symbol_col: str = "symbol") -> pl.DataFrame:
    lf = pl.scan_parquet(path)
    cols = lf.collect_schema().names()
    ts_col = "ts_event" if "ts_event" in cols else "timestamp"
    bid_col = "bid_px_00" if "bid_px_00" in cols else "bid"
    ask_col = "ask_px_00" if "ask_px_00" in cols else "ask"
    mid = ((pl.col(bid_col) + pl.col(ask_col)) * 0.5).alias("price")
    df = lf.select(
        pl.col(ts_col).cast(pl.Datetime("ms")).alias("timestamp"),
        pl.col(symbol_col).cast(pl.String).alias("symbol"),
        mid,
        pl.col(bid_col).cast(pl.Float64).alias("bid"),
        pl.col(ask_col).cast(pl.Float64).alias("ask"),
    ).collect()
    return _normalize_frame(df)


def load_alpaca_bars(
    symbols: list[str],
    start: str,
    end: str,
    timeframe: str = "1Min",
    spread_bps_fallback: float = 2.0,
    feed: str = "sip",
) -> pl.DataFrame:
    key = os.environ.get("ALPACA_API_KEY")
    secret = os.environ.get("ALPACA_SECRET_KEY")
    if not key or not secret:
        raise RuntimeError("ALPACA_API_KEY and ALPACA_SECRET_KEY must be set")

    rows: list[dict] = []
    page_token: str | None = None
    base_url = "https://data.alpaca.markets/v2/stocks/bars"
    headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}

    while True:
        params = {
            "symbols": ",".join(symbols),
            "timeframe": timeframe,
            "start": start,
            "end": end,
            "limit": "10000",
            "feed": feed,
        }
        if page_token:
            params["page_token"] = page_token
        url = f"{base_url}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        for sym, bars in payload.get("bars", {}).items():
            for bar in bars:
                px = float(bar["c"])
                half_s = 0.5 * px * spread_bps_fallback * 1e-4
                rows.append(
                    {
                        "timestamp": datetime.fromisoformat(bar["t"].replace("Z", "+00:00")).replace(tzinfo=None),
                        "symbol": sym,
                        "price": px,
                        "bid": px - half_s,
                        "ask": px + half_s,
                    }
                )
        page_token = payload.get("next_page_token")
        if not page_token:
            break

    if not rows:
        raise RuntimeError("No bars returned from Alpaca API")
    return _normalize_frame(pl.DataFrame(rows))


def load_polygon_bars(
    symbols: list[str],
    start_date: str,
    end_date: str,
    multiplier: int = 1,
    timespan: str = "minute",
    spread_bps_fallback: float = 2.0,
) -> pl.DataFrame:
    api_key = os.environ.get("POLYGON_API_KEY")
    if not api_key:
        raise RuntimeError("POLYGON_API_KEY must be set")

    rows: list[dict] = []
    for sym in symbols:
        url = (
            f"https://api.polygon.io/v2/aggs/ticker/{sym}/range/{multiplier}/{timespan}"
            f"/{start_date}/{end_date}?adjusted=true&sort=asc&limit=50000&apiKey={api_key}"
        )
        while url:
            with urllib.request.urlopen(url, timeout=30) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            for bar in payload.get("results", []):
                px = float(bar["c"])
                half_s = 0.5 * px * spread_bps_fallback * 1e-4
                rows.append(
                    {
                        "timestamp": datetime.utcfromtimestamp(bar["t"] / 1000.0),
                        "symbol": sym,
                        "price": px,
                        "bid": px - half_s,
                        "ask": px + half_s,
                    }
                )
            next_url = payload.get("next_url")
            url = f"{next_url}&apiKey={api_key}" if next_url else ""

    if not rows:
        raise RuntimeError("No bars returned from Polygon API")
    return _normalize_frame(pl.DataFrame(rows))
