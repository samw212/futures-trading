"""Backtest engines — bar-by-bar event-driven simulation.

Two engines:
  - ``Engine``  (new): Alpha → Risk → Execution pipeline.
  - ``LegacyEngine`` (old): Direct Strategy.on_bar() → list[Order].

Both share ``BacktestConfig`` and ``BacktestResult``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .alpha import AlphaModel, TargetPosition
from .contracts import ContractSpec, get_spec
from .data_loader import load_data
from .execution import ExecutionModel, MarketOrderExecution
from .indicators import IndicatorRegistry
from .orders import Fill, FillSimulator, Order
from .portfolio import Portfolio, TradeRecord
from .risk_model import NullRiskModel, RiskModel, SizedPosition
from .strategy import Strategy


# ======================================================================
# Shared dataclasses
# ======================================================================

@dataclass
class BacktestConfig:
    symbol: str
    start_date: str
    end_date: str
    interval: str = "5m"
    initial_capital: float = 100_000.0
    data_source: str = "yahoo"
    data_path: str | None = None
    fill_on_next_bar: bool = True  # True = orders from bar N fill on bar N+1


@dataclass
class BacktestResult:
    config: BacktestConfig
    equity_curve: pd.Series
    trades: list[TradeRecord]
    orders: list[Order]
    fills: list[Fill]
    metrics: dict = field(default_factory=dict)
    factors_df: pd.DataFrame = field(default_factory=pd.DataFrame)


# ======================================================================
# Helpers shared by both engines
# ======================================================================

def _load_df(config: BacktestConfig) -> pd.DataFrame:
    loader_kwargs = {}
    if config.data_path:
        loader_kwargs["data_dir"] = config.data_path

    df = load_data(
        symbol=config.symbol,
        start=config.start_date,
        end=config.end_date,
        source=config.data_source,
        interval=config.interval,
        **loader_kwargs,
    )
    if df.empty:
        raise ValueError("No data loaded. Check symbol, dates, and data source.")
    return df


def _build_equity_curve(portfolio: Portfolio) -> pd.Series:
    eq_data = portfolio.equity_curve
    return pd.Series(
        [e for _, e in eq_data],
        index=pd.DatetimeIndex([t for t, _ in eq_data]),
        name="equity",
    )


def _try_fill_pending(pending_orders, fill_sim, bar, ts, portfolio):
    """Try to fill pending orders.  Returns (still_pending, new_fills)."""
    still_pending = []
    new_fills = []
    for order in pending_orders:
        fill = fill_sim.try_fill(order, bar, ts)
        if fill is not None:
            portfolio.apply_fill(fill)
            new_fills.append(fill)
        else:
            if order.time_in_force == "DAY":
                order_date = order.timestamp.date() if hasattr(order.timestamp, "date") else None
                bar_date = ts.date() if hasattr(ts, "date") else None
                if order_date != bar_date:
                    continue  # expired
            still_pending.append(order)
    return still_pending, new_fills


# ======================================================================
# New Engine — Alpha → Risk → Execution pipeline
# ======================================================================

class Engine:
    """Bar-by-bar backtester with pluggable alpha, risk, and execution.

    Pipeline per bar:
      1. Mark-to-market portfolio at bar close.
      2. Fill pending orders against current bar.
      3. ``alpha.on_bar()``  → ``TargetPosition``  (direction + conviction)
      4. ``risk.adjust()``   → ``SizedPosition``   (quantity + stop)
      5. ``execution.generate_orders()`` → ``list[Order]``
      6. Queue or fill orders (controlled by ``fill_on_next_bar``).
    """

    def __init__(
        self,
        config: BacktestConfig,
        alpha: AlphaModel,
        risk: RiskModel | None = None,
        execution: ExecutionModel | None = None,
    ):
        self.config = config
        self.alpha = alpha
        self.risk = risk or NullRiskModel()
        self.execution = execution or MarketOrderExecution()

    def run(self) -> BacktestResult:
        df = _load_df(self.config)

        spec = get_spec(self.config.symbol)
        portfolio = Portfolio(self.config.initial_capital, spec)
        fill_sim = FillSimulator(spec)
        self.risk.reset()

        # --- Compute indicators ---
        registry = IndicatorRegistry(df, self.alpha.indicators())

        # --- Bar loop ---
        all_orders: list[Order] = []
        all_fills: list[Fill] = []
        pending_orders: list[Order] = []

        for i in range(len(registry)):
            ts = registry.timestamps[i]
            bar = registry.bar(i)

            # 1. Mark-to-market
            portfolio.update_mark(ts, bar["close"])

            # 2. Fill pending orders
            pending_orders, fills = _try_fill_pending(
                pending_orders, fill_sim, bar, ts, portfolio,
            )
            all_fills.extend(fills)

            # 3. Alpha → target direction
            target = self.alpha.on_bar(
                ts, bar, registry, portfolio.current_position,
            )

            # 4. Risk → sized position
            sized = self.risk.adjust(
                target, bar, portfolio.current_position, portfolio.equity, spec,
            )

            # 5. Execution → orders
            new_orders = self.execution.generate_orders(
                sized, portfolio.current_position, ts, bar,
            )

            # 6. Queue or fill
            if new_orders:
                all_orders.extend(new_orders)
                if self.config.fill_on_next_bar:
                    pending_orders.extend(new_orders)
                else:
                    for order in new_orders:
                        fill = fill_sim.try_fill(order, bar, ts)
                        if fill is not None:
                            portfolio.apply_fill(fill)
                            all_fills.append(fill)
                        else:
                            pending_orders.append(order)

        # --- Build result ---
        result = BacktestResult(
            config=self.config,
            equity_curve=_build_equity_curve(portfolio),
            trades=portfolio.trades,
            orders=all_orders,
            fills=all_fills,
            factors_df=registry.df,
        )

        from .evaluation import Evaluator
        result.metrics = Evaluator.compute_metrics(result)
        return result


# ======================================================================
# Legacy Engine — preserves old Strategy.on_bar() → list[Order] API
# ======================================================================

class LegacyEngine:
    """Bar-by-bar backtester using the original Strategy interface.

    Kept for backward compatibility with existing Strategy subclasses.
    Identical to the original Engine implementation.
    """

    def __init__(self, config: BacktestConfig, strategy: Strategy):
        self.config = config
        self.strategy = strategy

    def run(self) -> BacktestResult:
        df = _load_df(self.config)

        spec = get_spec(self.config.symbol)
        portfolio = Portfolio(self.config.initial_capital, spec)
        self.strategy.portfolio = portfolio
        fill_sim = FillSimulator(spec)

        from .factors import FactorPipeline
        factors = self.strategy.get_factors()
        pipeline = FactorPipeline(factors)
        factors_df = pipeline.compute_all(df)

        all_orders: list[Order] = []
        all_fills: list[Fill] = []
        pending_orders: list[Order] = []

        timestamps = factors_df.index.tolist()

        for i, ts in enumerate(timestamps):
            bar = factors_df.iloc[i]
            factor_values = bar

            portfolio.update_mark(ts, bar["close"])

            pending_orders, fills = _try_fill_pending(
                pending_orders, fill_sim, bar, ts, portfolio,
            )
            all_fills.extend(fills)
            for fill in fills:
                self.strategy.on_fill(fill)

            new_orders = self.strategy.on_bar(ts, bar, factor_values)
            if new_orders:
                all_orders.extend(new_orders)
                if self.config.fill_on_next_bar:
                    pending_orders.extend(new_orders)
                else:
                    for order in new_orders:
                        fill = fill_sim.try_fill(order, bar, ts)
                        if fill is not None:
                            portfolio.apply_fill(fill)
                            all_fills.append(fill)
                            self.strategy.on_fill(fill)
                        else:
                            pending_orders.append(order)

        result = BacktestResult(
            config=self.config,
            equity_curve=_build_equity_curve(portfolio),
            trades=portfolio.trades,
            orders=all_orders,
            fills=all_fills,
            factors_df=factors_df,
        )

        from .evaluation import Evaluator
        result.metrics = Evaluator.compute_metrics(result)
        return result
