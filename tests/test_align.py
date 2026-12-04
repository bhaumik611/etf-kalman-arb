from datetime import date, datetime

import numpy as np
import polars as pl

from etf_arb.config import BasketConfig, ConstituentSpec
from etf_arb.data.align import align_market_ticks


def _tiny_basket() -> BasketConfig:
    return BasketConfig(
        etf_symbol="XLK",
        etf_init_price=100.0,
        etf_spread_bps=2.0,
        creation_fee_bps=0.5,
        constituents=(
            ConstituentSpec("AAA", 0.5, 100.0, 0.2, 2.0, 1.0, 1.0),
            ConstituentSpec("BBB", 0.5, 50.0, 0.2, 2.0, 0.2, 1.0),
        ),
    )


def test_point_in_time_alignment_zero_leakage() -> None:
    basket = _tiny_basket()
    base = datetime(2025, 1, 6, 9, 30, 0)
    rows = [
        {"timestamp": base, "symbol": "XLK", "price": 100.0, "bid": 99.99, "ask": 100.01, "spread": 0.02, "session_date": date(2025, 1, 6), "regime": "normal"},
        {"timestamp": base, "symbol": "AAA", "price": 100.0, "bid": 99.99, "ask": 100.01, "spread": 0.02, "session_date": date(2025, 1, 6), "regime": "normal"},
        {"timestamp": base, "symbol": "BBB", "price": 50.0, "bid": 49.99, "ask": 50.01, "spread": 0.02, "session_date": date(2025, 1, 6), "regime": "normal"},
        # Tick at +250 ms must land at +1000 ms grid point, not +0 ms
        {"timestamp": datetime(2025, 1, 6, 9, 30, 0, 250000), "symbol": "AAA", "price": 102.0, "bid": 101.99, "ask": 102.01, "spread": 0.02, "session_date": date(2025, 1, 6), "regime": "normal"},
        {"timestamp": datetime(2025, 1, 6, 9, 30, 2, 0), "symbol": "XLK", "price": 101.0, "bid": 100.99, "ask": 101.01, "spread": 0.02, "session_date": date(2025, 1, 6), "regime": "normal"},
    ]
    df = pl.DataFrame(rows).with_columns(pl.col("timestamp").cast(pl.Datetime("ms")))
    aligned = align_market_ticks(df, basket, grid_ms=1000)

    assert aligned.obs_mask.shape == (3, 2)
    assert aligned.obs_mask[0, 0] and aligned.obs_mask[0, 1]
    assert np.isclose(np.exp(aligned.obs_log_prices[0, 0]), 100.0)
    # AAA tick at 09:30:00.250 appears at t=1 (09:30:01)
    assert aligned.obs_mask[1, 0]
    assert np.isclose(np.exp(aligned.obs_log_prices[1, 0]), 102.0)
    # BBB had no tick at t=1 or t=2; must stay masked out and NaN (no forward-fill)
    assert not aligned.obs_mask[1, 1]
    assert not aligned.obs_mask[2, 1]
    assert np.isnan(aligned.obs_log_prices[1, 1])
    assert np.isnan(aligned.obs_log_prices[2, 1])
    # Naive baseline retains forward-filled price
    assert np.isclose(aligned.naive_prices[2, 1], 50.0)
