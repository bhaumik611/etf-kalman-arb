from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta

import numpy as np
import polars as pl

from etf_arb.config import BasketConfig


@dataclass(frozen=True)
class DaySpec:
    session_date: date
    regime: str
    vol_mult: float = 1.0
    spread_mult: float = 1.0
    shock_sec: float | None = None
    shock_vol_mult: float = 1.0
    shock_spread_mult: float = 1.0
    halt_symbol: str | None = None
    halt_start_sec: float | None = None
    halt_duration_sec: float = 90.0
    outlier_rate: float = 0.0004


def default_regime_calendar(start_date: date = date(2025, 1, 6), n_days: int = 12) -> list[DaySpec]:
    specs: list[DaySpec] = []
    cur = start_date
    template = [
        ("normal", {}),
        ("normal", {}),
        ("cpi", {"vol_mult": 1.4, "spread_mult": 1.3, "shock_sec": 900.0, "shock_vol_mult": 3.2, "shock_spread_mult": 2.4, "outlier_rate": 0.0008}),
        ("normal", {}),
        ("earnings_gap", {"vol_mult": 1.3, "spread_mult": 1.2, "halt_symbol": "KLAC", "halt_start_sec": 2400.0, "halt_duration_sec": 120.0, "outlier_rate": 0.0018}),
        ("normal", {}),
        ("fomc", {"vol_mult": 1.1, "spread_mult": 1.1, "shock_sec": 5400.0, "shock_vol_mult": 3.8, "shock_spread_mult": 2.6, "outlier_rate": 0.0010}),
        ("normal", {}),
        ("normal", {}),
        ("earnings_gap", {"vol_mult": 1.25, "spread_mult": 1.2, "halt_symbol": "NVDA", "halt_start_sec": 3600.0, "halt_duration_sec": 90.0, "outlier_rate": 0.0015}),
        ("fomc", {"vol_mult": 1.15, "spread_mult": 1.1, "shock_sec": 4800.0, "shock_vol_mult": 3.4, "shock_spread_mult": 2.3, "outlier_rate": 0.0009}),
        ("normal", {}),
    ]
    for idx in range(n_days):
        while cur.weekday() >= 5:
            cur += timedelta(days=1)
        regime, kw = template[idx % len(template)]
        specs.append(DaySpec(session_date=cur, regime=regime, **kw))
        cur += timedelta(days=1)
    return specs


def _build_factor_cholesky(basket: BasketConfig) -> np.ndarray:
    n = basket.n_assets
    sec_per_year = 252.0 * 23400.0
    sqrt_sec = np.sqrt(sec_per_year)

    betas = np.array([c.beta_mkt for c in basket.constituents], dtype=np.float64)
    ann_vols = np.array([c.ann_vol for c in basket.constituents], dtype=np.float64)
    mkt_vol = 0.15
    tech_betas = np.where(np.array(basket.symbols) == "SPY", 0.0, 0.75)
    tech_vol = 0.14

    cov_ann = np.outer(betas * mkt_vol, betas * mkt_vol) + np.outer(tech_betas * tech_vol, tech_betas * tech_vol)
    sys_var = np.diag(cov_ann)
    idio_var = np.maximum(ann_vols**2 - sys_var, (0.35 * ann_vols) ** 2)
    cov_ann += np.diag(idio_var)
    cov_sec = cov_ann / sec_per_year
    return np.linalg.cholesky(cov_sec)


def _poisson_times_ms(rate_hz: float, duration_ms: int, rng: np.random.Generator) -> np.ndarray:
    expected = int(rate_hz * (duration_ms / 1000.0) * 1.25) + 32
    gaps_ms = rng.exponential(1000.0 / rate_hz, size=expected)
    times = np.cumsum(gaps_ms).astype(np.int64)
    while times[-1] < duration_ms:
        more = np.cumsum(rng.exponential(1000.0 / rate_hz, size=expected // 2)).astype(np.int64)
        times = np.concatenate([times, times[-1] + more])
    valid = times[(times > 0) & (times <= duration_ms)]
    return np.unique(np.concatenate([np.array([0], dtype=np.int64), valid]))


def _simulate_day(
    day: DaySpec,
    basket: BasketConfig,
    chol: np.ndarray,
    log_x0: np.ndarray,
    etf_hz: float,
    session_hours: float,
    rng: np.random.Generator,
) -> tuple[pl.DataFrame, np.ndarray]:
    duration_ms = int(round(session_hours * 3600.0 * 1000.0))
    n = basket.n_assets
    symbols = basket.symbols
    share_w = basket.share_weights
    spread_bps = np.array([c.spread_bps for c in basket.constituents], dtype=np.float64)

    const_times: list[np.ndarray] = []
    for i, c in enumerate(basket.constituents):
        t_i = _poisson_times_ms(c.arrival_hz, duration_ms, rng)
        if day.halt_symbol == c.symbol and day.halt_start_sec is not None:
            h0 = int(day.halt_start_sec * 1000.0)
            h1 = int((day.halt_start_sec + day.halt_duration_sec) * 1000.0)
            t_i = t_i[(t_i < h0) | (t_i > h1)]
        const_times.append(t_i)

    etf_times = _poisson_times_ms(etf_hz, duration_ms, rng)
    quote_grid = np.arange(0, duration_ms + 1, 1000, dtype=np.int64)
    all_ts = np.unique(np.concatenate([*const_times, etf_times, quote_grid]))
    m = len(all_ts)
    dt_sec = np.empty(m, dtype=np.float64)
    dt_sec[0] = 0.0
    dt_sec[1:] = np.diff(all_ts) / 1000.0

    vol_mult = np.full(m, day.vol_mult, dtype=np.float64)
    spread_mult = np.full(m, day.spread_mult, dtype=np.float64)
    if day.shock_sec is not None:
        s0 = int(day.shock_sec * 1000.0)
        s1 = s0 + 1800_000
        in_shock = (all_ts >= s0) & (all_ts <= s1)
        decay = np.exp(-(all_ts[in_shock] - s0) / 600_000.0)
        vol_mult[in_shock] = day.vol_mult + (day.shock_vol_mult - day.vol_mult) * decay
        spread_mult[in_shock] = day.spread_mult + (day.shock_spread_mult - day.spread_mult) * decay

    z = rng.standard_normal((m, n))
    shocks = (z @ chol.T) * (np.sqrt(dt_sec) * vol_mult)[:, None]
    shocks[0] = 0.0

    if day.halt_symbol is not None and day.halt_symbol in symbols and day.halt_start_sec is not None:
        h_idx = symbols.index(day.halt_symbol)
        h_event = int(np.searchsorted(all_ts, int(day.halt_start_sec * 1000.0)))
        if h_event < m:
            shocks[h_event, h_idx] += rng.choice([-1.0, 1.0]) * 0.018

    log_paths = log_x0[None, :] + np.cumsum(shocks, axis=0)
    px_paths = np.exp(log_paths)
    true_nav = px_paths @ share_w

    etf_spread_arr = true_nav * (basket.etf_spread_bps * 1e-4) * spread_mult
    const_spread_paths = px_paths * (spread_bps[None, :] * 1e-4) * spread_mult[:, None]
    fee_dollars = true_nav * (basket.creation_fee_bps * 1e-4)
    theta_true = 0.5 * etf_spread_arr + 0.5 * (const_spread_paths @ share_w) + fee_dollars

    mispricing = np.zeros(m, dtype=np.float64)
    flow_noise = rng.standard_normal(m)
    flow_burst = (rng.random(m) < (0.011 * dt_sec)) * rng.choice([-1.0, 1.0], size=m) * rng.uniform(0.07, 0.16, size=m)
    kappa_in = 0.04
    kappa_out = 1.2
    sigma_z = 0.017

    for k in range(1, m):
        dt = dt_sec[k]
        z_prev = mispricing[k - 1]
        th = theta_true[k]
        if abs(z_prev) > th:
            target = np.sign(z_prev) * (0.85 * th)
            drift = -kappa_out * (z_prev - target) * dt
        else:
            drift = -kappa_in * z_prev * dt
        diff = sigma_z * vol_mult[k] * np.sqrt(dt) * flow_noise[k] + flow_burst[k]
        mispricing[k] = z_prev + drift + diff

    etf_mid_path = true_nav + mispricing

    base_dt = datetime.combine(day.session_date, datetime.min.time()) + timedelta(hours=9, minutes=30)
    ts_col_list: list[np.ndarray] = []
    sym_col_list: list[np.ndarray] = []
    px_col_list: list[np.ndarray] = []
    bid_col_list: list[np.ndarray] = []
    ask_col_list: list[np.ndarray] = []
    sp_col_list: list[np.ndarray] = []
    trade_col_list: list[np.ndarray] = []

    etf_idx = np.searchsorted(all_ts, etf_times)
    etf_sp = etf_spread_arr[etf_idx]
    etf_m = etf_mid_path[etf_idx]
    etf_trade = etf_m + rng.choice([-0.5, 0.5], size=len(etf_idx)) * etf_sp * 0.25
    ts_col_list.append(etf_times)
    sym_col_list.append(np.full(len(etf_idx), basket.etf_symbol))
    px_col_list.append(etf_trade)
    bid_col_list.append(etf_m - 0.5 * etf_sp)
    ask_col_list.append(etf_m + 0.5 * etf_sp)
    sp_col_list.append(etf_sp)
    trade_col_list.append(np.ones(len(etf_idx), dtype=bool))

    quote_idx = np.searchsorted(all_ts, quote_grid)
    for i, sym in enumerate(symbols):
        c_ts = const_times[i]
        c_idx = np.searchsorted(all_ts, c_ts)
        mid = px_paths[c_idx, i]
        sp = const_spread_paths[c_idx, i]
        bounce = rng.choice([-0.5, 0.5], size=len(c_idx)) * sp * 0.85
        trade_px = mid + bounce

        if day.outlier_rate > 0.0:
            is_out = rng.random(len(c_idx)) < day.outlier_rate
            if np.any(is_out):
                signs = rng.choice([-1.0, 1.0], size=int(np.sum(is_out)))
                mags = rng.uniform(0.008, 0.025, size=int(np.sum(is_out)))
                trade_px[is_out] *= np.exp(signs * mags)

        ts_col_list.append(c_ts)
        sym_col_list.append(np.full(len(c_idx), sym))
        px_col_list.append(trade_px)
        bid_col_list.append(mid - 0.5 * sp)
        ask_col_list.append(mid + 0.5 * sp)
        sp_col_list.append(sp)
        trade_col_list.append(np.ones(len(c_idx), dtype=bool))

        q_ts = quote_grid
        q_idx = quote_idx
        q_sp = const_spread_paths[q_idx, i].copy()
        if day.halt_symbol == sym and day.halt_start_sec is not None:
            h0 = int(day.halt_start_sec * 1000.0)
            h1 = int((day.halt_start_sec + day.halt_duration_sec) * 1000.0)
            halted = (q_ts >= h0) & (q_ts <= h1)
            q_sp[halted] *= 6.0
        q_mid = px_paths[q_idx, i]
        ts_col_list.append(q_ts)
        sym_col_list.append(np.full(len(q_ts), sym))
        px_col_list.append(q_mid)
        bid_col_list.append(q_mid - 0.5 * q_sp)
        ask_col_list.append(q_mid + 0.5 * q_sp)
        sp_col_list.append(q_sp)
        trade_col_list.append(np.zeros(len(q_ts), dtype=bool))

    all_ms = np.concatenate(ts_col_list)
    day_df = pl.DataFrame(
        {
            "offset_ms": all_ms,
            "symbol": np.concatenate(sym_col_list),
            "price": np.concatenate(px_col_list),
            "bid": np.concatenate(bid_col_list),
            "ask": np.concatenate(ask_col_list),
            "spread": np.concatenate(sp_col_list),
            "is_trade": np.concatenate(trade_col_list),
        }
    ).with_columns(
        (pl.lit(base_dt).cast(pl.Datetime("ms")) + pl.duration(milliseconds=pl.col("offset_ms"))).alias("timestamp"),
        pl.lit(day.session_date).alias("session_date"),
        pl.lit(day.regime).alias("regime"),
    ).drop("offset_ms").select(
        ["timestamp", "symbol", "price", "bid", "ask", "spread", "session_date", "regime", "is_trade"]
    ).sort(["timestamp", "symbol", "is_trade"])

    return day_df, log_paths[-1]


def generate_synthetic_dataset(
    basket: BasketConfig,
    days: list[DaySpec] | None = None,
    session_hours: float = 3.0,
    etf_hz: float = 20.0,
    seed: int = 42,
) -> pl.DataFrame:
    if days is None:
        days = default_regime_calendar()
    rng = np.random.default_rng(seed)
    chol = _build_factor_cholesky(basket)
    log_x = np.log(basket.init_prices)

    frames: list[pl.DataFrame] = []
    for day in days:
        day_df, log_x = _simulate_day(day, basket, chol, log_x, etf_hz, session_hours, rng)
        frames.append(day_df)
    return pl.concat(frames).sort(["timestamp", "symbol"])
