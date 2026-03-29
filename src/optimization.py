from __future__ import annotations

import itertools
from copy import deepcopy
from dataclasses import dataclass

from .engine import BacktestConfig, BacktestResult, Engine
from .strategy import Strategy


@dataclass
class SweepResult:
    param_grid: list[dict]
    results: list[BacktestResult]
    best_params: dict
    best_metric_value: float
    metric_name: str


class ParameterSweep:
    """Grid search over strategy parameters."""

    def __init__(
        self,
        strategy_cls: type[Strategy],
        config: BacktestConfig,
        param_grid: dict[str, list],
        metric: str = "sharpe_ratio",
        maximize: bool = True,
    ):
        self.strategy_cls = strategy_cls
        self.config = config
        self.param_grid = param_grid
        self.metric = metric
        self.maximize = maximize

    def run(self, verbose: bool = True) -> SweepResult:
        keys = list(self.param_grid.keys())
        values = list(self.param_grid.values())
        combos = [dict(zip(keys, v)) for v in itertools.product(*values)]

        results = []
        best_val = float("-inf") if self.maximize else float("inf")
        best_params = combos[0] if combos else {}

        from .contracts import get_spec

        spec = get_spec(self.config.symbol)

        for i, params in enumerate(combos):
            if verbose:
                print(f"  [{i + 1}/{len(combos)}] {params}", end=" ... ")

            strategy = self.strategy_cls(
                symbol=self.config.symbol,
                spec=spec,
                params=params,
            )
            engine = Engine(self.config, strategy)
            result = engine.run()
            results.append(result)

            val = result.metrics.get(self.metric, 0)
            if verbose:
                print(f"{self.metric}={val:.4f}")

            if self.maximize and val > best_val:
                best_val = val
                best_params = params
            elif not self.maximize and val < best_val:
                best_val = val
                best_params = params

        return SweepResult(
            param_grid=combos,
            results=results,
            best_params=best_params,
            best_metric_value=best_val,
            metric_name=self.metric,
        )


class WalkForwardOptimizer:
    """Rolling window optimization: optimize in-sample, test out-of-sample."""

    def __init__(
        self,
        strategy_cls: type[Strategy],
        config: BacktestConfig,
        param_grid: dict[str, list],
        in_sample_days: int = 60,
        out_of_sample_days: int = 20,
        metric: str = "sharpe_ratio",
    ):
        self.strategy_cls = strategy_cls
        self.config = config
        self.param_grid = param_grid
        self.in_sample_days = in_sample_days
        self.out_of_sample_days = out_of_sample_days
        self.metric = metric

    def run(self, verbose: bool = True) -> list[BacktestResult]:
        import pandas as pd

        start = pd.Timestamp(self.config.start_date)
        end = pd.Timestamp(self.config.end_date)
        window_size = pd.Timedelta(days=self.in_sample_days)
        oos_size = pd.Timedelta(days=self.out_of_sample_days)

        oos_results = []
        cursor = start

        fold = 1
        while cursor + window_size + oos_size <= end:
            is_start = cursor
            is_end = cursor + window_size
            oos_start = is_end
            oos_end = is_end + oos_size

            if verbose:
                print(
                    f"\n  Fold {fold}: "
                    f"IS [{is_start.date()} → {is_end.date()}] | "
                    f"OOS [{oos_start.date()} → {oos_end.date()}]"
                )

            # In-sample optimization
            is_config = BacktestConfig(
                symbol=self.config.symbol,
                start_date=str(is_start.date()),
                end_date=str(is_end.date()),
                interval=self.config.interval,
                initial_capital=self.config.initial_capital,
                data_source=self.config.data_source,
                data_path=self.config.data_path,
                fill_on_next_bar=self.config.fill_on_next_bar,
            )

            sweep = ParameterSweep(
                self.strategy_cls, is_config, self.param_grid,
                metric=self.metric, maximize=True,
            )
            sweep_result = sweep.run(verbose=False)

            if verbose:
                print(f"    Best IS params: {sweep_result.best_params} "
                      f"({self.metric}={sweep_result.best_metric_value:.4f})")

            # Out-of-sample test with best params
            oos_config = BacktestConfig(
                symbol=self.config.symbol,
                start_date=str(oos_start.date()),
                end_date=str(oos_end.date()),
                interval=self.config.interval,
                initial_capital=self.config.initial_capital,
                data_source=self.config.data_source,
                data_path=self.config.data_path,
                fill_on_next_bar=self.config.fill_on_next_bar,
            )

            from .contracts import get_spec

            spec = get_spec(self.config.symbol)
            strategy = self.strategy_cls(
                symbol=self.config.symbol,
                spec=spec,
                params=sweep_result.best_params,
            )
            engine = Engine(oos_config, strategy)
            oos_result = engine.run()
            oos_results.append(oos_result)

            if verbose:
                oos_val = oos_result.metrics.get(self.metric, 0)
                print(f"    OOS {self.metric}={oos_val:.4f}, "
                      f"trades={oos_result.metrics.get('num_trades', 0)}")

            cursor = oos_end
            fold += 1

        return oos_results
