from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PerfSummary:
    variant: str
    net_pnl: float
    net_bps: float
    sharpe: float
    sortino: float
    max_drawdown_bps: float
    turnover: float
    n_trades: int
    win_rate: float


def compute_fair_value_rmse(
    etf_mid: np.ndarray,
    fair_nav: np.ndarray,
    session_ids: np.ndarray,
    horizon_steps: int = 1,
) -> float:
    if horizon_steps == 0:
        err = etf_mid - fair_nav
        return float(np.sqrt(np.mean(err * err)))
    same_sess = session_ids[horizon_steps:] == session_ids[:-horizon_steps]
    target = etf_mid[horizon_steps:][same_sess]
    pred = fair_nav[:-horizon_steps][same_sess]
    err = target - pred
    return float(np.sqrt(np.mean(err * err)))


def summarize_performance(
    variant: str,
    equity: np.ndarray,
    trade_pnls: np.ndarray,
    traded_notional: float,
    capital_base: float,
    dt_sec: float,
    session_hours: float = 3.0,
    bar_sec: float = 300.0,
) -> PerfSummary:
    net_pnl = float(equity[-1])
    net_bps = (net_pnl / capital_base) * 1e4

    step = max(int(round(bar_sec / dt_sec)), 1)
    sampled = equity[::step]
    if sampled[-1] != equity[-1]:
        sampled = np.append(sampled, equity[-1])
    rets = np.diff(sampled) / capital_base

    bars_per_year = 252.0 * (session_hours * 3600.0 / bar_sec)
    mu = float(np.mean(rets)) if len(rets) > 0 else 0.0
    sd = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
    sharpe = (mu / sd) * np.sqrt(bars_per_year) if sd > 1e-12 else 0.0

    downside = rets[rets < 0.0]
    down_sd = float(np.sqrt(np.mean(downside * downside))) if len(downside) > 0 else 0.0
    sortino = (mu / down_sd) * np.sqrt(bars_per_year) if down_sd > 1e-12 else 0.0

    peak = np.maximum.accumulate(np.concatenate([[0.0], equity]))
    dd = np.concatenate([[0.0], equity]) - peak
    max_dd_bps = (float(np.min(dd)) / capital_base) * 1e4

    n_trades = int(len(trade_pnls))
    win_rate = float(np.mean(trade_pnls > 0.0)) if n_trades > 0 else 0.0
    turnover = traded_notional / capital_base

    return PerfSummary(
        variant=variant,
        net_pnl=net_pnl,
        net_bps=net_bps,
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown_bps=max_dd_bps,
        turnover=turnover,
        n_trades=n_trades,
        win_rate=win_rate,
    )
