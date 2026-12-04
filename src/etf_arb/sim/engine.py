from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from etf_arb.config import BasketConfig, SimConfig
from etf_arb.data.align import AlignedMarketData


@dataclass
class DelayedQuotes:
    latency_ms: float
    etf_bid: np.ndarray
    etf_ask: np.ndarray
    etf_mid: np.ndarray
    const_bids: np.ndarray
    const_asks: np.ndarray
    const_mids: np.ndarray


@dataclass
class SimResult:
    equity: np.ndarray
    positions: np.ndarray
    trade_pnls: np.ndarray
    trade_regimes: list[str]
    traded_notional: float
    mispricing: np.ndarray
    theta: np.ndarray
    band: np.ndarray


def build_delayed_quotes(
    raw_ticks: pl.DataFrame,
    aligned: AlignedMarketData,
    basket: BasketConfig,
    latency_ms: float,
) -> DelayedQuotes:
    if latency_ms <= 0.0:
        return DelayedQuotes(
            latency_ms=0.0,
            etf_bid=aligned.etf_bid,
            etf_ask=aligned.etf_ask,
            etf_mid=aligned.etf_mid,
            const_bids=aligned.const_bids,
            const_asks=aligned.const_asks,
            const_mids=0.5 * (aligned.const_bids + aligned.const_asks),
        )

    t_len = len(aligned.timestamps)
    n_assets = basket.n_assets
    delay_i64 = int(round(latency_ms))

    grid_df = pl.DataFrame(
        {
            "grid_ts": pl.Series(aligned.timestamps).cast(pl.Datetime("ms")),
            "session_id": aligned.session_ids,
        }
    ).with_columns(
        pl.col("grid_ts").dt.date().alias("session_date"),
        pl.col("grid_ts").max().over("session_id").alias("sess_end"),
    ).with_columns(
        pl.min_horizontal(
            pl.col("grid_ts") + pl.duration(milliseconds=delay_i64),
            pl.col("sess_end"),
        ).alias("exec_ts")
    ).select(["exec_ts", "session_date"])

    ticks_sorted = raw_ticks.sort(["session_date", "timestamp"])

    etf_ticks = ticks_sorted.filter(pl.col("symbol") == basket.etf_symbol).select(
        "session_date",
        "timestamp",
        pl.col("bid").alias("b"),
        pl.col("ask").alias("a"),
    )
    etf_exec = grid_df.join_asof(
        etf_ticks,
        left_on="exec_ts",
        right_on="timestamp",
        by="session_date",
        strategy="backward",
        check_sortedness=False,
    )
    etf_bid = np.where(
        etf_exec["b"].is_not_null().to_numpy(),
        etf_exec["b"].fill_null(0.0).to_numpy(),
        aligned.etf_bid,
    )
    etf_ask = np.where(
        etf_exec["a"].is_not_null().to_numpy(),
        etf_exec["a"].fill_null(0.0).to_numpy(),
        aligned.etf_ask,
    )

    const_bids = np.empty((t_len, n_assets), dtype=np.float64)
    const_asks = np.empty((t_len, n_assets), dtype=np.float64)
    for i, sym in enumerate(basket.symbols):
        sym_ticks = ticks_sorted.filter(pl.col("symbol") == sym).select(
            "session_date",
            "timestamp",
            pl.col("bid").alias("b"),
            pl.col("ask").alias("a"),
        )
        joined = grid_df.join_asof(
            sym_ticks,
            left_on="exec_ts",
            right_on="timestamp",
            by="session_date",
            strategy="backward",
            check_sortedness=False,
        )
        b_arr = joined["b"].to_numpy()
        a_arr = joined["a"].to_numpy()
        const_bids[:, i] = np.where(np.isnan(b_arr), aligned.const_bids[:, i], b_arr)
        const_asks[:, i] = np.where(np.isnan(a_arr), aligned.const_asks[:, i], a_arr)

    return DelayedQuotes(
        latency_ms=latency_ms,
        etf_bid=etf_bid,
        etf_ask=etf_ask,
        etf_mid=0.5 * (etf_bid + etf_ask),
        const_bids=const_bids,
        const_asks=const_asks,
        const_mids=0.5 * (const_bids + const_asks),
    )


def run_arb_simulation(
    aligned: AlignedMarketData,
    fair_nav: np.ndarray,
    sigma_nav: np.ndarray,
    basket: BasketConfig,
    cfg: SimConfig,
    quotes: DelayedQuotes | None = None,
) -> SimResult:
    if quotes is None:
        quotes = DelayedQuotes(
            latency_ms=0.0,
            etf_bid=aligned.etf_bid,
            etf_ask=aligned.etf_ask,
            etf_mid=aligned.etf_mid,
            const_bids=aligned.const_bids,
            const_asks=aligned.const_asks,
            const_mids=0.5 * (aligned.const_bids + aligned.const_asks),
        )

    t_len = len(aligned.etf_mid)
    share_w = basket.share_weights
    fee_rate = cfg.creation_fee_bps * 1e-4

    mispricing = aligned.etf_mid - fair_nav
    basket_half_spread = 0.5 * (aligned.const_spreads @ share_w)
    fee_dollars = aligned.etf_mid * fee_rate
    theta = 0.5 * aligned.etf_spread + basket_half_spread + fee_dollars
    band = theta + cfg.gamma * sigma_nav

    basket_bid_val = quotes.const_bids @ share_w
    basket_ask_val = quotes.const_asks @ share_w
    basket_mid_val = quotes.const_mids @ share_w
    lot = float(cfg.lot_size)

    positions = np.zeros(t_len, dtype=np.int8)
    equity = np.zeros(t_len, dtype=np.float64)
    trade_pnls: list[float] = []
    trade_regimes: list[str] = []

    pos = 0
    entry_cash = 0.0
    realized_pnl = 0.0
    traded_notional = 0.0

    for t in range(t_len):
        is_eod = (t == t_len - 1) or (aligned.session_ids[t] != aligned.session_ids[t + 1])
        m_t = mispricing[t]
        th_t = theta[t]
        b_t = band[t]

        if pos == 0 and not is_eod:
            if m_t > b_t:
                # Short ETF at bid, buy basket at ask
                pos = -1
                entry_cash = (quotes.etf_bid[t] - basket_ask_val[t]) * lot
                traded_notional += (quotes.etf_bid[t] + basket_ask_val[t]) * lot
            elif m_t < -b_t:
                # Buy ETF at ask, short basket at bid
                pos = 1
                entry_cash = (-quotes.etf_ask[t] + basket_bid_val[t]) * lot
                traded_notional += (quotes.etf_ask[t] + basket_bid_val[t]) * lot
        elif pos != 0:
            reverted = (pos == -1 and m_t <= cfg.unwind_frac * th_t) or (
                pos == 1 and m_t >= -cfg.unwind_frac * th_t
            )
            if is_eod or reverted:
                fee = quotes.etf_mid[t] * fee_rate * lot
                if is_eod and not reverted:
                    if pos == -1:
                        exit_cash = (-quotes.etf_ask[t] + basket_bid_val[t]) * lot - fee
                        traded_notional += (quotes.etf_ask[t] + basket_bid_val[t]) * lot
                    else:
                        exit_cash = (quotes.etf_bid[t] - basket_ask_val[t]) * lot - fee
                        traded_notional += (quotes.etf_bid[t] + basket_ask_val[t]) * lot
                else:
                    # Passive / AP-conversion unwind at mid + creation/redemption fee
                    if pos == -1:
                        exit_cash = (-quotes.etf_mid[t] + basket_mid_val[t]) * lot - fee
                    else:
                        exit_cash = (quotes.etf_mid[t] - basket_mid_val[t]) * lot - fee
                    traded_notional += (quotes.etf_mid[t] + basket_mid_val[t]) * lot

                pnl = entry_cash + exit_cash
                realized_pnl += pnl
                trade_pnls.append(pnl)
                trade_regimes.append(str(aligned.regimes[t]))
                pos = 0
                entry_cash = 0.0

        positions[t] = pos
        if pos == 0:
            equity[t] = realized_pnl
        elif pos == -1:
            mtm = (-aligned.etf_mid[t] + 0.5 * (aligned.const_bids[t] + aligned.const_asks[t]) @ share_w) * lot
            equity[t] = realized_pnl + entry_cash + mtm
        else:
            mtm = (aligned.etf_mid[t] - 0.5 * (aligned.const_bids[t] + aligned.const_asks[t]) @ share_w) * lot
            equity[t] = realized_pnl + entry_cash + mtm

    return SimResult(
        equity=equity,
        positions=positions,
        trade_pnls=np.array(trade_pnls, dtype=np.float64),
        trade_regimes=trade_regimes,
        traded_notional=traded_notional,
        mispricing=mispricing,
        theta=theta,
        band=band,
    )
