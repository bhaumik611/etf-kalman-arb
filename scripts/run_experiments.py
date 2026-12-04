from __future__ import annotations

import argparse
from pathlib import Path

from etf_arb.config import load_basket_config
from etf_arb.data.providers import load_ticks_parquet
from etf_arb.experiments.run_all import run_experiment_suite


def _print_summary(res: dict) -> None:
    b = res["benchmark"]
    print(f"\nKalman step: mean={b['step_mean_us']:.2f} us, p99={b['step_p99_us']:.2f} us ({b['n_grid_steps']:,} grid steps)")

    print("\n--- Exp 1: Fair-Value Prediction RMSE ($) ---")
    for h, row in res["experiment_1_rmse"].items():
        print(f"  +{h:>3}: Naive={row['Naive iNAV']:.4f} | StdKF={row['Standard Kalman']:.4f} | HuberKF={row['Huber Kalman']:.4f}")

    print("\n--- Exp 2: Ablation Matrix (10 ms latency) ---")
    for row in res["experiment_2_ablation"]:
        print(
            f"  {row['variant']:<18} Sharpe={row['sharpe']:6.2f}  Sortino={row['sortino']:6.2f}  "
            f"Net={row['net_bps']:7.1f} bps  MaxDD={row['max_drawdown_bps']:7.1f} bps  "
            f"Turn={row['turnover']:5.1f}x  Trades={row['n_trades']:4d}  Win={row['win_rate']*100:4.1f}%"
        )

    print("\n--- Exp 3: Latency Decay (Huber + Deadband) ---")
    for row in res["experiment_3_latency"]:
        if row["variant"] == "Huber + Deadband":
            print(
                f"  {int(row['latency_ms']):>6} ms: Sharpe={row['sharpe']:6.2f}  "
                f"Net={row['net_bps']:7.1f} bps  Trades={row['n_trades']:4d}"
            )

    print("\n--- Exp 4: Stress-Regime Breakdown (Net bps) ---")
    regs = res["experiment_4_regimes"]
    for reg in ["normal", "cpi", "fomc", "earnings_gap"]:
        if reg in regs["Huber + Deadband"]:
            n_bps = regs["Naive iNAV"][reg]["net_bps"]
            s_bps = regs["Standard Kalman"][reg]["net_bps"]
            h_bps = regs["Huber + Deadband"][reg]["net_bps"]
            min_w = regs["Huber + Deadband"][reg]["min_huber_w"]
            print(f"  {reg:<13}: Naive={n_bps:7.1f}  StdKF={s_bps:7.1f}  Huber+DB={h_bps:7.1f}  (min Huber w={min_w:.3f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all ETF fair-value & arbitrage experiments")
    parser.add_argument("--config", default="config/xlk_basket.json")
    parser.add_argument("--parquet", default="")
    parser.add_argument("--out", default="reports")
    parser.add_argument("--hours", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    basket = load_basket_config(args.config)
    ticks = load_ticks_parquet(args.parquet) if args.parquet else None
    res = run_experiment_suite(
        basket=basket,
        output_dir=Path(args.out),
        raw_ticks=ticks,
        session_hours=args.hours,
        seed=args.seed,
    )
    _print_summary(res)


if __name__ == "__main__":
    main()
