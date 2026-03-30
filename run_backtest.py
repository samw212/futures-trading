#!/usr/bin/env python3
"""Run a single-strategy backtest from the command line.

Examples:
  python run_backtest.py
  python run_backtest.py --symbol NQ --interval 1m
  python run_backtest.py --source csv --data-path data/raw
  python run_backtest.py --no-plot --save-plot results.png
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.contracts import get_spec
from src.engine import BacktestConfig, Engine
from src.evaluation import Evaluator
from strategies.mean_reversion_es import MeanReversionES


def parse_args():
    p = argparse.ArgumentParser(description="Futures backtest runner")
    p.add_argument("--symbol", default="ES", help="Futures symbol (default: ES)")
    p.add_argument("--start", default="2026-03-09", help="Start date")
    p.add_argument("--end", default="2026-03-23", help="End date")
    p.add_argument("--interval", default="5m", help="Bar interval (default: 5m)")
    p.add_argument("--capital", type=float, default=100_000, help="Initial capital")
    p.add_argument("--source", default="yahoo", choices=["yahoo", "csv", "parquet"])
    p.add_argument("--data-path", default=None, help="Data directory for csv/parquet")
    p.add_argument("--no-plot", action="store_true", help="Skip chart display")
    p.add_argument("--save-plot", default=None, help="Save chart to file")
    return p.parse_args()


def main():
    args = parse_args()

    config = BacktestConfig(
        symbol=args.symbol,
        start_date=args.start,
        end_date=args.end,
        interval=args.interval,
        initial_capital=args.capital,
        data_source=args.source,
        data_path=args.data_path,
    )

    spec = get_spec(args.symbol)
    strategy = MeanReversionES(symbol=args.symbol, spec=spec, params={})

    print(f"Running {strategy.name} on {args.symbol} "
          f"({args.start} to {args.end}, {args.interval})...")

    result = Engine(config, strategy).run()

    print(Evaluator.summary_report(result))

    if not args.no_plot or args.save_plot:
        Evaluator.plot_results(result, save_path=args.save_plot)


if __name__ == "__main__":
    main()
