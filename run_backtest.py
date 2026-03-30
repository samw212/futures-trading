#!/usr/bin/env python3
"""
Futures Backtesting Framework — Entry Point

Supports both the new Alpha→Risk→Execution pipeline and the legacy
Strategy interface.

Usage:
    python run_backtest.py                          # new engine (AlphaModel)
    python run_backtest.py --legacy                 # legacy engine (Strategy)
    python run_backtest.py --symbol NQ              # different contract
    python run_backtest.py --interval 1m            # 1-minute bars
    python run_backtest.py --risk atr               # ATR position sizing
    python run_backtest.py --optimize               # parameter sweep
    python run_backtest.py --source csv --data-path data/raw  # load from CSV
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.contracts import get_spec
from src.engine import BacktestConfig, Engine, LegacyEngine
from src.evaluation import Evaluator
from src.optimization import ParameterSweep


def parse_args():
    p = argparse.ArgumentParser(description="Futures Backtesting Framework")
    p.add_argument("--symbol", default="ES", help="Futures symbol (default: ES)")
    p.add_argument("--start", default="2026-03-09", help="Start date")
    p.add_argument("--end", default="2026-03-23", help="End date")
    p.add_argument("--interval", default="5m", help="Bar interval (1m, 5m, 15m)")
    p.add_argument("--capital", type=float, default=100_000, help="Initial capital")
    p.add_argument("--source", default="yahoo", choices=["yahoo", "csv", "parquet"])
    p.add_argument("--data-path", default=None, help="Path to data directory")
    p.add_argument("--optimize", action="store_true", help="Run parameter sweep")
    p.add_argument("--legacy", action="store_true", help="Use legacy Strategy engine")
    p.add_argument("--risk", default="null", choices=["null", "atr"],
                   help="Risk model: null (1 contract) or atr (ATR sizing)")
    p.add_argument("--no-plot", action="store_true", help="Skip plotting")
    p.add_argument("--save-plot", default=None, help="Save plot to file")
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

    if args.optimize:
        # Optimization still uses the legacy interface (ParameterSweep expects Strategy)
        from strategies.mean_reversion_es import MeanReversionES

        print(f"\nParameter Sweep — {args.symbol} Mean Reversion")
        print("=" * 60)

        param_grid = {
            "zscore_period": [10, 20, 30],
            "entry_threshold": [1.5, 2.0, 2.5, 3.0],
            "exit_threshold": [0.0, 0.3, 0.5],
        }

        sweep = ParameterSweep(
            strategy_cls=MeanReversionES,
            config=config,
            param_grid=param_grid,
            metric="sharpe_ratio",
        )
        sweep_result = sweep.run(verbose=True)

        print(f"\nBest parameters: {sweep_result.best_params}")
        print(f"Best Sharpe: {sweep_result.best_metric_value:.4f}")

        best_idx = sweep_result.param_grid.index(sweep_result.best_params)
        best_result = sweep_result.results[best_idx]
        print(Evaluator.summary_report(best_result))

        if not args.no_plot:
            Evaluator.plot_results(best_result, save_path=args.save_plot)

    elif args.legacy:
        # --- Legacy engine (backward compatible) ---
        from strategies.mean_reversion_es import MeanReversionES

        print(f"\nBacktest (Legacy Engine) — {args.symbol} Mean Reversion")
        print(f"Period: {args.start} to {args.end} | Interval: {args.interval}")
        print("Loading data...")

        strategy = MeanReversionES(
            symbol=args.symbol, spec=spec,
            params={"zscore_period": 20, "entry_threshold": 2.0, "exit_threshold": 0.3},
        )
        result = LegacyEngine(config, strategy).run()
        print(Evaluator.summary_report(result))

        if not args.no_plot:
            Evaluator.plot_results(result, save_path=args.save_plot)

    else:
        # --- New engine (Alpha → Risk → Execution) ---
        from strategies.mean_reversion_es import MeanReversionESAlpha

        print(f"\nBacktest (New Engine) — {args.symbol} Mean Reversion")
        print(f"Period: {args.start} to {args.end} | Interval: {args.interval}")
        print("Loading data...")

        alpha = MeanReversionESAlpha(
            symbol=args.symbol, spec=spec,
            params={"zscore_period": 20, "entry_threshold": 2.0, "exit_threshold": 0.3},
        )

        # Select risk model
        risk = None
        if args.risk == "atr":
            from src.risk_model import ATRSizingRiskModel
            risk = ATRSizingRiskModel(
                risk_per_trade=0.01,
                atr_column="atr_14",
                atr_stop_mult=3.0,
                dd_half=0.10,
                dd_flat=0.20,
            )
            print("  Risk model: ATR sizing (1% risk/trade, 3x ATR stop)")

        result = Engine(config, alpha, risk=risk).run()
        print(Evaluator.summary_report(result))

        if not args.no_plot:
            Evaluator.plot_results(result, save_path=args.save_plot)


if __name__ == "__main__":
    main()
