from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .contracts import ContractSpec, get_spec
from .data_loader import load_data
from .factors import FactorPipeline
from .orders import Fill, FillSimulator, Order
from .portfolio import Portfolio, TradeRecord
from .strategy import Strategy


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


class Engine:
    """Bar-by-bar event-driven backtester."""

    def __init__(self, config: BacktestConfig, strategy: Strategy):
        self.config = config
        self.strategy = strategy

    def run(self) -> BacktestResult:
        # --- Load data ---
        loader_kwargs = {}
        if self.config.data_path:
            loader_kwargs["data_dir"] = self.config.data_path

        df = load_data(
            symbol=self.config.symbol,
            start=self.config.start_date,
            end=self.config.end_date,
            source=self.config.data_source,
            interval=self.config.interval,
            **loader_kwargs,
        )

        if df.empty:
            raise ValueError("No data loaded. Check symbol, dates, and data source.")

        # --- Setup ---
        spec = get_spec(self.config.symbol)
        portfolio = Portfolio(self.config.initial_capital, spec)
        self.strategy.portfolio = portfolio
        fill_sim = FillSimulator(spec)

        # --- Compute factors ---
        factors = self.strategy.get_factors()
        pipeline = FactorPipeline(factors)
        factors_df = pipeline.compute_all(df)

        # --- Bar loop ---
        all_orders: list[Order] = []
        all_fills: list[Fill] = []
        pending_orders: list[Order] = []

        timestamps = factors_df.index.tolist()

        for i, ts in enumerate(timestamps):
            bar = factors_df.iloc[i]
            factor_values = bar  # includes OHLCV + factor columns

            # 1. Mark-to-market at current bar's close
            portfolio.update_mark(ts, bar["close"])

            # 2. Try to fill pending orders against this bar
            still_pending = []
            for order in pending_orders:
                fill = fill_sim.try_fill(order, bar, ts)
                if fill is not None:
                    trade = portfolio.apply_fill(fill)
                    all_fills.append(fill)
                    self.strategy.on_fill(fill)
                else:
                    # Check time-in-force
                    if order.time_in_force == "DAY":
                        order_date = order.timestamp.date() if hasattr(order.timestamp, "date") else None
                        bar_date = ts.date() if hasattr(ts, "date") else None
                        if order_date != bar_date:
                            continue  # expired
                    still_pending.append(order)
            pending_orders = still_pending

            # 3. Strategy generates new orders
            new_orders = self.strategy.on_bar(ts, bar, factor_values)
            if new_orders:
                all_orders.extend(new_orders)
                if self.config.fill_on_next_bar:
                    pending_orders.extend(new_orders)
                else:
                    # Fill immediately against current bar
                    for order in new_orders:
                        fill = fill_sim.try_fill(order, bar, ts)
                        if fill is not None:
                            trade = portfolio.apply_fill(fill)
                            all_fills.append(fill)
                            self.strategy.on_fill(fill)
                        else:
                            pending_orders.append(order)

        # --- Build equity curve ---
        eq_data = portfolio.equity_curve
        equity_curve = pd.Series(
            [e for _, e in eq_data],
            index=pd.DatetimeIndex([t for t, _ in eq_data]),
            name="equity",
        )

        result = BacktestResult(
            config=self.config,
            equity_curve=equity_curve,
            trades=portfolio.trades,
            orders=all_orders,
            fills=all_fills,
            factors_df=factors_df,
        )

        # --- Compute metrics ---
        from .evaluation import Evaluator

        result.metrics = Evaluator.compute_metrics(result)

        return result
