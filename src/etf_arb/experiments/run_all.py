from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from etf_arb.config import BasketConfig, FilterConfig, SimConfig
from etf_arb.data.align import AlignedMarketData, align_market_ticks
from etf_arb.data.synthetic import generate_synthetic_dataset
from etf_arb.experiments.plots import (
    plot_ablation_equity,
    plot_latency_decay,
    plot_regime_breakdown,
    plot_rmse_and_trace,
)
from etf_arb.model.kalman import RobustAsyncKalmanFilter, run_kalman_filter
from etf_arb.sim.engine import build_delayed_quotes, run_arb_simulation
from etf_arb.sim.metrics import PerfSummary, compute_fair_value_rmse, summarize_performance


def _benchmark_step_us(n_assets: int, iters: int = 5000) -> tuple[float, float]:
    kf = RobustAsyncKalmanFilter(n_assets=n_assets, huber_delta=2.5)
    Q = np.eye(n_assets) * 1e-8
    rng = np.random.default_rng(7)
    active = np.array([0, 1, 2, 5, 15], dtype=np.int64)
    r_diag = np.full(len(active), 1e-8)
    times_us = np.empty(iters, dtype=np.float64)
    for i in range(iters):
        y = rng.normal(0.0, 1e-4, size=len(active))
        t0 = time.perf_counter_ns()
        kf.step(y, active, Q, r_diag)
        times_us[i] = (time.perf_counter_ns() - t0) / 1000.0
    return float(np.mean(times_us)), float(np.percentile(times_us, 99))


def _regime_metrics(
    aligned: AlignedMarketData,
    equity: np.ndarray,
    min_huber_w: np.ndarray,
    capital_base: float,
    session_hours: float,
) -> dict[str, dict[str, float]]:
    regime_names = ["normal", "cpi", "fomc", "earnings_gap"]
    step_rets = np.diff(np.concatenate([[0.0], equity]))
    out: dict[str, dict[str, float]] = {}

    for reg in regime_names:
        mask = aligned.regimes == reg
        if not np.any(mask):
            continue
        reg_pnl = float(np.sum(step_rets[mask]))
        reg_eq = np.cumsum(step_rets[mask])
        summary = summarize_performance(
            variant=reg,
            equity=reg_eq,
            trade_pnls=np.array([reg_pnl]),
            traded_notional=capital_base,
            capital_base=capital_base,
            dt_sec=aligned.dt_sec,
            session_hours=session_hours,
        )
        out[reg] = {
            "net_bps": summary.net_bps,
            "sharpe": summary.sharpe,
            "max_dd_bps": summary.max_drawdown_bps,
            "min_huber_w": float(np.min(min_huber_w[mask])),
        }
    return out


def run_experiment_suite(
    basket: BasketConfig,
    output_dir: Path,
    raw_ticks: pl.DataFrame | None = None,
    n_days: int = 12,
    session_hours: float = 3.0,
    seed: int = 42,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    if raw_ticks is None:
        raw_ticks = generate_synthetic_dataset(
            basket=basket,
            session_hours=session_hours,
            seed=seed,
        )

    aligned = align_market_ticks(raw_ticks, basket, grid_ms=1000)
    filter_cfg = FilterConfig(dt_sec=aligned.dt_sec)
    share_w = basket.share_weights

    naive_nav = aligned.naive_prices @ share_w
    zeros_sigma = np.zeros_like(naive_nav)

    std_out = run_kalman_filter(aligned, basket, filter_cfg, robust=False)
    huber_out = run_kalman_filter(aligned, basket, filter_cfg, robust=True)

    mean_us, p99_us = _benchmark_step_us(basket.n_assets)

    # Experiment 1: Fair-Value Prediction RMSE
    horizons = [0, 1, 5, 15]
    rmse_table: dict[str, dict[str, float]] = {}
    rmse_lists: dict[str, list[float]] = {"Naive iNAV": [], "Standard Kalman": [], "Huber Kalman": []}
    for h in horizons:
        r_naive = compute_fair_value_rmse(aligned.etf_mid, naive_nav, aligned.session_ids, h)
        r_std = compute_fair_value_rmse(aligned.etf_mid, std_out.fair_nav, aligned.session_ids, h)
        r_hub = compute_fair_value_rmse(aligned.etf_mid, huber_out.fair_nav, aligned.session_ids, h)
        rmse_table[f"{h}s"] = {
            "Naive iNAV": r_naive,
            "Standard Kalman": r_std,
            "Huber Kalman": r_hub,
        }
        rmse_lists["Naive iNAV"].append(r_naive)
        rmse_lists["Standard Kalman"].append(r_std)
        rmse_lists["Huber Kalman"].append(r_hub)

    capital_base = basket.etf_init_price * 100.0
    base_quotes = build_delayed_quotes(raw_ticks, aligned, basket, latency_ms=0.0)

    # Experiment 2: Ablation Matrix (at 10 ms baseline execution latency)
    quotes_10ms = build_delayed_quotes(raw_ticks, aligned, basket, latency_ms=10.0)
    variants = [
        ("Naive iNAV", naive_nav, zeros_sigma, 0.0),
        ("Standard Kalman", std_out.fair_nav, zeros_sigma, 0.0),
        ("Huber Kalman", huber_out.fair_nav, zeros_sigma, 0.0),
        ("Huber + Deadband", huber_out.fair_nav, huber_out.sigma_nav, 1.5),
    ]

    ablation_summaries: list[PerfSummary] = []
    ablation_equities: dict[str, np.ndarray] = {}
    ablation_sims = {}
    for name, nav, sig, gamma in variants:
        sim_cfg = SimConfig(gamma=gamma, creation_fee_bps=basket.creation_fee_bps, lot_size=100)
        res = run_arb_simulation(aligned, nav, sig, basket, sim_cfg, quotes=quotes_10ms)
        summary = summarize_performance(
            variant=name,
            equity=res.equity,
            trade_pnls=res.trade_pnls,
            traded_notional=res.traded_notional,
            capital_base=capital_base,
            dt_sec=aligned.dt_sec,
            session_hours=session_hours,
        )
        ablation_summaries.append(summary)
        ablation_equities[name] = res.equity
        ablation_sims[name] = res

    # Experiment 3: Latency Decay Curve
    latencies_ms = [0.0, 10.0, 100.0, 1000.0, 60000.0]
    quotes_cache = {0.0: base_quotes, 10.0: quotes_10ms}
    for ms in latencies_ms:
        if ms not in quotes_cache:
            quotes_cache[ms] = build_delayed_quotes(raw_ticks, aligned, basket, latency_ms=ms)

    latency_rows: list[dict] = []
    sharpe_map: dict[str, list[float]] = {"Huber + Deadband": [], "Standard Kalman": [], "Naive iNAV": []}
    pnl_bps_map: dict[str, list[float]] = {"Huber + Deadband": [], "Standard Kalman": [], "Naive iNAV": []}

    lat_variants = [
        ("Huber + Deadband", huber_out.fair_nav, huber_out.sigma_nav, 1.5),
        ("Standard Kalman", std_out.fair_nav, zeros_sigma, 0.0),
        ("Naive iNAV", naive_nav, zeros_sigma, 0.0),
    ]
    for ms in latencies_ms:
        q_ms = quotes_cache[ms]
        for v_name, nav, sig, gamma in lat_variants:
            sim_cfg = SimConfig(gamma=gamma, creation_fee_bps=basket.creation_fee_bps, lot_size=100)
            res = run_arb_simulation(aligned, nav, sig, basket, sim_cfg, quotes=q_ms)
            summ = summarize_performance(
                variant=v_name,
                equity=res.equity,
                trade_pnls=res.trade_pnls,
                traded_notional=res.traded_notional,
                capital_base=capital_base,
                dt_sec=aligned.dt_sec,
                session_hours=session_hours,
            )
            sharpe_map[v_name].append(summ.sharpe)
            pnl_bps_map[v_name].append(summ.net_bps)
            latency_rows.append(
                {
                    "latency_ms": ms,
                    "variant": v_name,
                    "sharpe": summ.sharpe,
                    "net_bps": summ.net_bps,
                    "n_trades": summ.n_trades,
                }
            )

    # Experiment 4: Stress-Regime Breakdown
    regime_names = ["normal", "cpi", "fomc", "earnings_gap"]
    regime_breakdown: dict[str, dict[str, dict[str, float]]] = {}
    regime_plot_data: dict[str, list[float]] = {}
    for v_name in ["Naive iNAV", "Standard Kalman", "Huber + Deadband"]:
        reg_m = _regime_metrics(
            aligned=aligned,
            equity=ablation_equities[v_name],
            min_huber_w=huber_out.min_huber_weight,
            capital_base=capital_base,
            session_hours=session_hours,
        )
        regime_breakdown[v_name] = reg_m
        regime_plot_data[v_name] = [reg_m[r]["net_bps"] for r in regime_names if r in reg_m]

    plot_rmse_and_trace(
        fig_dir / "fig1_fair_value_rmse.png",
        horizons_sec=horizons,
        rmse_by_model=rmse_lists,
        etf_mid=aligned.etf_mid,
        naive_nav=naive_nav,
        std_nav=std_out.fair_nav,
        huber_nav=huber_out.fair_nav,
        min_huber_w=huber_out.min_huber_weight,
        regimes=aligned.regimes,
    )
    plot_ablation_equity(
        fig_dir / "fig2_ablation_equity.png",
        equity_curves=ablation_equities,
        capital_base=capital_base,
        dt_sec=aligned.dt_sec,
    )
    plot_latency_decay(
        fig_dir / "fig3_latency_decay.png",
        latencies_ms=latencies_ms,
        sharpe_map=sharpe_map,
        pnl_bps_map=pnl_bps_map,
    )
    plot_regime_breakdown(
        fig_dir / "fig4_stress_regimes.png",
        regimes=[r for r in regime_names if r in regime_breakdown["Huber + Deadband"]],
        pnl_by_variant=regime_plot_data,
    )

    results = {
        "benchmark": {"step_mean_us": mean_us, "step_p99_us": p99_us, "n_grid_steps": len(aligned.etf_mid)},
        "experiment_1_rmse": rmse_table,
        "experiment_2_ablation": [s.__dict__ for s in ablation_summaries],
        "experiment_3_latency": latency_rows,
        "experiment_4_regimes": regime_breakdown,
    }
    (output_dir / "summary.json").write_text(json.dumps(results, indent=2))
    return results
