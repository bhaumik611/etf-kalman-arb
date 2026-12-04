from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 9.5,
        }
    )


def plot_rmse_and_trace(
    out_path: Path,
    horizons_sec: list[int],
    rmse_by_model: dict[str, list[float]],
    etf_mid: np.ndarray,
    naive_nav: np.ndarray,
    std_nav: np.ndarray,
    huber_nav: np.ndarray,
    min_huber_w: np.ndarray,
    regimes: np.ndarray,
) -> None:
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.4))

    colors = {"Naive iNAV": "#8c8c8c", "Standard Kalman": "#1f77b4", "Huber Kalman": "#d62728"}
    for name, vals in rmse_by_model.items():
        ax1.plot(horizons_sec, vals, marker="o", linewidth=2.0, label=name, color=colors.get(name))
    ax1.set_title("Fair-Value Prediction RMSE vs Horizon")
    ax1.set_xlabel("Forecast Horizon (s)")
    ax1.set_ylabel("RMSE vs Future ETF Mid ($)")
    ax1.legend(frameon=False)

    idx_candidates = np.flatnonzero(regimes == "earnings_gap")
    start = int(idx_candidates[0] + 2300) if len(idx_candidates) > 2600 else 0
    end = min(start + 260, len(etf_mid))
    sl = slice(start, end)
    t_ax = np.arange(end - start)

    ax2.plot(t_ax, etf_mid[sl], color="#111111", linewidth=1.4, label="XLK Mid")
    ax2.plot(t_ax, naive_nav[sl], color="#8c8c8c", linewidth=1.1, alpha=0.85, label="Naive iNAV")
    ax2.plot(t_ax, std_nav[sl], color="#1f77b4", linewidth=1.2, alpha=0.85, label="Standard Kalman")
    ax2.plot(t_ax, huber_nav[sl], color="#d62728", linewidth=1.5, label="Huber Kalman")

    spikes = np.flatnonzero(min_huber_w[sl] < 0.7)
    if len(spikes) > 0:
        ax2.scatter(spikes, huber_nav[sl][spikes], color="#ff7f0e", s=28, zorder=5, label="Huber Downweighted")

    ax2.set_title("Stress Window Tracking (Earnings Gap / Outliers)")
    ax2.set_xlabel("Elapsed Seconds")
    ax2.set_ylabel("Price ($)")
    ax2.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_ablation_equity(
    out_path: Path,
    equity_curves: dict[str, np.ndarray],
    capital_base: float,
    dt_sec: float,
) -> None:
    _apply_style()
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    colors = {
        "Naive iNAV": "#8c8c8c",
        "Standard Kalman": "#1f77b4",
        "Huber Kalman": "#ff7f0e",
        "Huber + Deadband": "#2ca02c",
    }
    step = max(int(round(60.0 / dt_sec)), 1)
    for name, eq in equity_curves.items():
        bps = (eq[::step] / capital_base) * 1e4
        hrs = np.arange(len(bps)) / 60.0
        ax.plot(hrs, bps, linewidth=1.8, label=name, color=colors.get(name))

    ax.axhline(0.0, color="#444444", linewidth=0.8, linestyle="--")
    ax.set_title("Cumulative Net PnL Across Ablation Variants")
    ax.set_xlabel("Trading Hours")
    ax.set_ylabel("Cumulative PnL (bps)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_latency_decay(
    out_path: Path,
    latencies_ms: list[float],
    sharpe_map: dict[str, list[float]],
    pnl_bps_map: dict[str, list[float]],
) -> None:
    _apply_style()
    labels = [f"{int(ms)} ms" if ms < 1000 else (f"{int(ms // 1000)} s" if ms < 60000 else "1 min") for ms in latencies_ms]
    x = np.arange(len(labels))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    colors = {"Huber + Deadband": "#2ca02c", "Standard Kalman": "#1f77b4", "Naive iNAV": "#8c8c8c"}
    for name, vals in sharpe_map.items():
        ax1.plot(x, vals, marker="o", linewidth=2.0, label=name, color=colors.get(name))
    ax1.axhline(0.0, color="#444444", linewidth=0.8, linestyle="--")
    ax1.set_xticks(x, labels)
    ax1.set_title("Net Sharpe vs Execution Latency")
    ax1.set_xlabel("Execution Latency")
    ax1.set_ylabel("Annualized Sharpe")
    ax1.legend(frameon=False)

    for name, vals in pnl_bps_map.items():
        ax2.plot(x, vals, marker="s", linewidth=2.0, label=name, color=colors.get(name))
    ax2.axhline(0.0, color="#444444", linewidth=0.8, linestyle="--")
    ax2.set_xticks(x, labels)
    ax2.set_title("Net PnL (bps) vs Execution Latency")
    ax2.set_xlabel("Execution Latency")
    ax2.set_ylabel("Net PnL (bps)")
    ax2.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_regime_breakdown(
    out_path: Path,
    regimes: list[str],
    pnl_by_variant: dict[str, list[float]],
) -> None:
    _apply_style()
    fig, ax = plt.subplots(figsize=(9.8, 4.2))
    x = np.arange(len(regimes))
    width = 0.24
    colors = {"Naive iNAV": "#8c8c8c", "Standard Kalman": "#1f77b4", "Huber + Deadband": "#2ca02c"}

    for idx, (name, vals) in enumerate(pnl_by_variant.items()):
        offset = (idx - (len(pnl_by_variant) - 1) / 2.0) * width
        ax.bar(x + offset, vals, width=width, label=name, color=colors.get(name))

    ax.axhline(0.0, color="#444444", linewidth=0.8, linestyle="--")
    ax.set_xticks(x, [r.replace("_", " ").upper() for r in regimes])
    ax.set_title("Regime PnL Breakdown (bps of Notional)")
    ax.set_ylabel("Net PnL (bps)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
