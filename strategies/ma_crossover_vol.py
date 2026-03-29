"""Dual Moving Average Crossover with Volatility Targeting

Based on Baltas & Kosowski (2013).
Go long when fast EMA > slow EMA, short otherwise.
Position: 1 contract, always in the market.
"""

from __future__ import annotations

import pandas as pd

from src.factors import EMA, ATR, Factor
from src.orders import Order, OrderSide, OrderType
from src.strategy import Strategy


class MACrossoverVol(Strategy):

    @property
    def name(self) -> str:
        return "ma_crossover_vol"

    def get_factors(self) -> list[Factor]:
        fast = self.params.get("fast_period", 8)
        slow = self.params.get("slow_period", 32)
        return [EMA(period=fast), EMA(period=slow), ATR(period=20)]

    def on_bar(self, timestamp, bar, factors) -> list[Order]:
        fast = self.params.get("fast_period", 8)
        slow = self.params.get("slow_period", 32)
        fast_col = f"ema_{fast}"
        slow_col = f"ema_{slow}"

        if fast_col not in factors.index or pd.isna(factors[fast_col]):
            return []
        if slow_col not in factors.index or pd.isna(factors[slow_col]):
            return []

        fast_val = factors[fast_col]
        slow_val = factors[slow_col]
        pos = self.portfolio.current_position
        orders = []

        target = 1 if fast_val > slow_val else -1

        if pos == 0:
            side = OrderSide.BUY if target == 1 else OrderSide.SELL
            orders.append(Order(timestamp, self.symbol, side, OrderType.MARKET, 1))
        elif pos > 0 and target == -1:
            orders.append(Order(timestamp, self.symbol, OrderSide.SELL, OrderType.MARKET, 1))
            orders.append(Order(timestamp, self.symbol, OrderSide.SELL, OrderType.MARKET, 1))
        elif pos < 0 and target == 1:
            orders.append(Order(timestamp, self.symbol, OrderSide.BUY, OrderType.MARKET, 1))
            orders.append(Order(timestamp, self.symbol, OrderSide.BUY, OrderType.MARKET, 1))

        return orders
