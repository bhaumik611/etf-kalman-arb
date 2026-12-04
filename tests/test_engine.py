from datetime import date, datetime, timedelta

import numpy as np
import polars as pl

from etf_arb.config import BasketConfig, ConstituentSpec, SimConfig
from etf_arb.data.align import AlignedMarketData
from etf_arb.sim.engine import build_delayed_quotes, run_arb_simulation


def _basket() -> BasketConfig:
    return BasketConfig(
        etf_symbol="XLK",
        etf_init_price=100.0,
        etf_spread_bps=2.0,
        creation_fee_bps=0.5,
        constituents=(
            ConstituentSpec("AAA", 0.5, 100.0, 0.2, 2.0, 1.0, 1.0),
            ConstituentSpec("BBB", 0.5, 100.0, 0.2, 2.0, 1.0, 1.0),
        ),
    )


def _synthetic_aligned(etf_mids: list[float], fair_val: float = 100.0) -> tuple[AlignedMarketData, np.ndarray]:
    t_len = len(etf_mids)
    base = datetime(2025, 1, 6, 9, 30, 0)
    ts = np.array([base + timedelta(seconds=i) for i in range(t_len)], dtype="datetime64[ms]")
    ts_ms = ts.astype("int64")
    etf_arr = np.array(etf_mids, dtype=np.float64)
    sp = np.full(t_len, 0.02, dtype=np.float64)
    c_mid = np.full((t_len, 2), fair_val, dtype=np.float64)
    c_sp = np.full((t_len, 2), 0.02, dtype=np.float64)

    aligned = AlignedMarketData(
        timestamps=ts,
        timestamps_ms=ts_ms,
        session_ids=np.zeros(t_len, dtype=np.int64),
        regimes=np.array(["normal"] * t_len),
        etf_mid=etf_arr,
        etf_bid=etf_arr - 0.5 * sp,
        etf_ask=etf_arr + 0.5 * sp,
        etf_spread=sp,
        obs_log_prices=np.log(c_mid),
        obs_mask=np.ones((t_len, 2), dtype=bool),
        naive_prices=c_mid,
        const_bids=c_mid - 0.5 * c_sp,
        const_asks=c_mid + 0.5 * c_sp,
        const_spreads=c_sp,
        symbols=["AAA", "BBB"],
        dt_sec=1.0,
    )
    return aligned, np.full(t_len, fair_val, dtype=np.float64)


def test_arb_enters_and_unwinds_profitably() -> None:
    basket = _basket()
    # Theta = 0.01 + 0.01 + 0.005 = 0.025; spike ETF to 100.08 (> Theta) then revert to 100.00
    aligned, fair_nav = _synthetic_aligned([100.00, 100.08, 100.05, 100.00, 100.00])
    sigma = np.zeros(5)
    cfg = SimConfig(gamma=1.0, unwind_frac=0.25, creation_fee_bps=0.5, lot_size=100)

    res = run_arb_simulation(aligned, fair_nav, sigma, basket, cfg)
    assert res.positions[1] == -1
    assert res.positions[3] == 0
    assert len(res.trade_pnls) == 1
    assert res.trade_pnls[0] > 0.0


def test_deadband_blocks_uncertain_trade_and_eod_closes() -> None:
    basket = _basket()
    aligned, fair_nav = _synthetic_aligned([100.00, 100.06, 100.06, 100.06])

    # High uncertainty blocks trade
    res_blocked = run_arb_simulation(
        aligned, fair_nav, np.full(4, 0.05), basket, SimConfig(gamma=1.5, lot_size=100)
    )
    assert np.all(res_blocked.positions == 0)
    assert len(res_blocked.trade_pnls) == 0

    # Zero uncertainty enters and forces EOD unwind on last step
    res_open = run_arb_simulation(
        aligned, fair_nav, np.zeros(4), basket, SimConfig(gamma=0.0, lot_size=100)
    )
    assert res_open.positions[1] == -1
    assert res_open.positions[-1] == 0
    assert len(res_open.trade_pnls) == 1


def test_delayed_quotes_lookup() -> None:
    basket = _basket()
    aligned, _ = _synthetic_aligned([100.00, 100.00, 100.00])
    t0 = datetime(2025, 1, 6, 9, 30, 0)
    rows = [
        {"timestamp": t0, "symbol": "XLK", "price": 100.0, "bid": 99.99, "ask": 100.01, "spread": 0.02, "session_date": date(2025, 1, 6), "regime": "normal"},
        {"timestamp": t0 + timedelta(milliseconds=200), "symbol": "XLK", "price": 100.5, "bid": 100.49, "ask": 100.51, "spread": 0.02, "session_date": date(2025, 1, 6), "regime": "normal"},
        {"timestamp": t0, "symbol": "AAA", "price": 100.0, "bid": 99.99, "ask": 100.01, "spread": 0.02, "session_date": date(2025, 1, 6), "regime": "normal"},
        {"timestamp": t0, "symbol": "BBB", "price": 100.0, "bid": 99.99, "ask": 100.01, "spread": 0.02, "session_date": date(2025, 1, 6), "regime": "normal"},
    ]
    raw = pl.DataFrame(rows).with_columns(pl.col("timestamp").cast(pl.Datetime("ms")))
    delayed = build_delayed_quotes(raw, aligned, basket, latency_ms=250.0)
    assert np.isclose(delayed.etf_bid[0], 100.49)
    assert np.isclose(delayed.etf_ask[0], 100.51)
