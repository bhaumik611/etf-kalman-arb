from __future__ import annotations

import argparse
from pathlib import Path

from etf_arb.config import load_basket_config
from etf_arb.data.providers import load_alpaca_bars, load_databento_parquet, load_polygon_bars
from etf_arb.data.synthetic import generate_synthetic_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch or generate intraday ticks for ETF arbitrage")
    parser.add_argument("--config", default="config/xlk_basket.json")
    parser.add_argument("--source", choices=["synthetic", "alpaca", "polygon", "databento"], default="synthetic")
    parser.add_argument("--out", default="data/xlk_ticks.parquet")
    parser.add_argument("--start", default="2025-01-06")
    parser.add_argument("--end", default="2025-01-24")
    parser.add_argument("--input-parquet", default="")
    parser.add_argument("--hours", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    basket = load_basket_config(args.config)
    symbols = [basket.etf_symbol, *basket.symbols]

    if args.source == "synthetic":
        df = generate_synthetic_dataset(basket, session_hours=args.hours, seed=args.seed)
    elif args.source == "alpaca":
        df = load_alpaca_bars(symbols, start=f"{args.start}T09:30:00Z", end=f"{args.end}T16:00:00Z")
    elif args.source == "polygon":
        df = load_polygon_bars(symbols, start_date=args.start, end_date=args.end)
    else:
        if not args.input_parquet:
            raise ValueError("--input-parquet is required for databento source")
        df = load_databento_parquet(args.input_parquet)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out_path)
    print(f"Wrote {df.height:,} rows to {out_path}")


if __name__ == "__main__":
    main()
