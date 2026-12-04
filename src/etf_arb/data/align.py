from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from etf_arb.config import BasketConfig


@dataclass
class AlignedMarketData:
    timestamps: np.ndarray
    timestamps_ms: np.ndarray
    session_ids: np.ndarray
    regimes: np.ndarray
    etf_mid: np.ndarray
    etf_bid: np.ndarray
    etf_ask: np.ndarray
    etf_spread: np.ndarray
    obs_log_prices: np.ndarray
    obs_mask: np.ndarray
    naive_prices: np.ndarray
    const_bids: np.ndarray
    const_asks: np.ndarray
    const_spreads: np.ndarray
    symbols: list[str]
    dt_sec: float


def align_market_ticks(
    ticks: pl.DataFrame,
    basket: BasketConfig,
    grid_ms: int = 1000,
) -> AlignedMarketData:
    symbols = basket.symbols
    n_assets = basket.n_assets
    etf_sym = basket.etf_symbol
    all_syms = [etf_sym, *symbols]

    has_trade_flag = "is_trade" in ticks.columns
    base_lf = ticks.lazy().filter(pl.col("symbol").is_in(all_syms)).sort("timestamp")
    if not has_trade_flag:
        base_lf = base_lf.with_columns(pl.lit(True).alias("is_trade"))

    bucketed_lf = base_lf.with_columns(
        (
            ((pl.col("timestamp").dt.epoch("ms") + grid_ms - 1) // grid_ms) * grid_ms
        )
        .cast(pl.Datetime("ms"))
        .alias("grid_ts")
    )

    df_quotes = (
        bucketed_lf.group_by(["session_date", "grid_ts", "symbol"])
        .agg(
            pl.col("price").last(),
            pl.col("bid").last(),
            pl.col("ask").last(),
            pl.col("spread").last(),
            pl.col("regime").last(),
        )
        .collect()
    )

    df_trades = (
        bucketed_lf.filter(pl.col("is_trade"))
        .group_by(["session_date", "grid_ts", "symbol"])
        .agg(pl.col("price").last().alias("trade_px"))
        .collect()
    )

    sessions = df_quotes.group_by("session_date").agg(
        pl.col("grid_ts").min().alias("t_min"),
        pl.col("grid_ts").max().alias("t_max"),
        pl.col("regime").first().alias("regime"),
    ).sort("session_date")

    grid_frames = []
    for row in sessions.iter_rows(named=True):
        ts_range = pl.datetime_range(
            row["t_min"],
            row["t_max"],
            interval=f"{grid_ms}ms",
            time_unit="ms",
            eager=True,
        )
        grid_frames.append(
            pl.DataFrame(
                {
                    "session_date": [row["session_date"]] * len(ts_range),
                    "grid_ts": ts_range,
                    "regime": [row["regime"]] * len(ts_range),
                }
            )
        )

    grid_df = (
        pl.concat(grid_frames)
        .sort(["session_date", "grid_ts"])
        .with_columns(pl.col("session_date").rle_id().alias("session_id"))
    )
    t_len = grid_df.height

    etf_obs = df_quotes.filter(pl.col("symbol") == etf_sym).select(
        "session_date",
        "grid_ts",
        ((pl.col("bid") + pl.col("ask")) * 0.5).alias("etf_mid"),
        pl.col("bid").alias("etf_bid"),
        pl.col("ask").alias("etf_ask"),
        pl.col("spread").alias("etf_spread"),
    )
    etf_joined = (
        grid_df.join(etf_obs, on=["session_date", "grid_ts"], how="left")
        .with_columns(
            pl.col("etf_mid").forward_fill().over("session_id").fill_null(basket.etf_init_price),
            pl.col("etf_bid").forward_fill().over("session_id").fill_null(
                basket.etf_init_price * (1.0 - 0.5 * basket.etf_spread_bps * 1e-4)
            ),
            pl.col("etf_ask").forward_fill().over("session_id").fill_null(
                basket.etf_init_price * (1.0 + 0.5 * basket.etf_spread_bps * 1e-4)
            ),
            pl.col("etf_spread").forward_fill().over("session_id").fill_null(
                basket.etf_init_price * basket.etf_spread_bps * 1e-4
            ),
        )
    )

    obs_log_prices = np.full((t_len, n_assets), np.nan, dtype=np.float64)
    obs_mask = np.zeros((t_len, n_assets), dtype=bool)
    naive_prices = np.empty((t_len, n_assets), dtype=np.float64)
    const_bids = np.empty((t_len, n_assets), dtype=np.float64)
    const_asks = np.empty((t_len, n_assets), dtype=np.float64)
    const_spreads = np.empty((t_len, n_assets), dtype=np.float64)

    base_keys = grid_df.select("session_date", "grid_ts", "session_id")
    init_prices = basket.init_prices
    init_spreads = np.array([c.spread_bps * 1e-4 * c.init_price for c in basket.constituents])

    for i, sym in enumerate(symbols):
        sym_trd = df_trades.filter(pl.col("symbol") == sym).select(
            "session_date",
            "grid_ts",
            pl.col("trade_px").alias("px"),
        )
        sym_qt = df_quotes.filter(pl.col("symbol") == sym).select(
            "session_date",
            "grid_ts",
            pl.col("bid").alias("b"),
            pl.col("ask").alias("a"),
            pl.col("spread").alias("sp"),
        )
        joined = (
            base_keys.join(sym_trd, on=["session_date", "grid_ts"], how="left")
            .join(sym_qt, on=["session_date", "grid_ts"], how="left")
        )
        active = joined["px"].is_not_null().to_numpy()
        obs_mask[:, i] = active
        raw_px = joined["px"].to_numpy()
        obs_log_prices[active, i] = np.log(raw_px[active])

        filled = joined.with_columns(
            pl.col("px").forward_fill().over("session_id").fill_null(init_prices[i]),
            pl.col("b").forward_fill().over("session_id").fill_null(init_prices[i] - 0.5 * init_spreads[i]),
            pl.col("a").forward_fill().over("session_id").fill_null(init_prices[i] + 0.5 * init_spreads[i]),
            pl.col("sp").forward_fill().over("session_id").fill_null(init_spreads[i]),
        )
        naive_prices[:, i] = filled["px"].to_numpy()
        const_bids[:, i] = filled["b"].to_numpy()
        const_asks[:, i] = filled["a"].to_numpy()
        const_spreads[:, i] = filled["sp"].to_numpy()

    return AlignedMarketData(
        timestamps=grid_df["grid_ts"].to_numpy(),
        timestamps_ms=grid_df["grid_ts"].dt.epoch("ms").to_numpy(),
        session_ids=grid_df["session_id"].to_numpy(),
        regimes=grid_df["regime"].to_numpy(),
        etf_mid=etf_joined["etf_mid"].to_numpy(),
        etf_bid=etf_joined["etf_bid"].to_numpy(),
        etf_ask=etf_joined["etf_ask"].to_numpy(),
        etf_spread=etf_joined["etf_spread"].to_numpy(),
        obs_log_prices=obs_log_prices,
        obs_mask=obs_mask,
        naive_prices=naive_prices,
        const_bids=const_bids,
        const_asks=const_asks,
        const_spreads=const_spreads,
        symbols=symbols,
        dt_sec=grid_ms / 1000.0,
    )
