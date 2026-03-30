"""Dual Moving Average Crossover with Volatility Targeting

Based on Baltas & Kosowski (2013).
Go long when fast EMA > slow EMA, short otherwise.
Always in the market.

Supports both the new AlphaModel interface and the legacy Strategy interface.
"""

from __future__ import annotations

import pandas as pd

from src.alpha import AlphaModel, TargetPosition
from src.contracts import ContractSpec
from src.factors import EMA, ATR, Factor
from src.indicators import IndicatorRegistry
from src.orders import Order, OrderSide, OrderType
from src.strategy import Strategy


# ======================================================================
# New interface — AlphaModel
# ======================================================================

class MACrossoverVolAlpha(AlphaModel):
    """EMA crossover as an AlphaModel.

    Signal strength is proportional to the normalized EMA spread.
    """

    def __init__(self, symbol: str, spec: ContractSpec, params: dict | None = None):
        super().__init__(symbol, spec, params)
        fast = self.params.get("fast_period", 8)
        slow = self.params.get("slow_period", 32)
        self.fast_ema = EMA(period=fast)
        self.slow_ema = EMA(period=slow)
        self.atr = ATR(period=20)

    @property
    def name(self) -> str:
        return "ma_crossover_vol"

    def indicators(self) -> list[Factor]:
        return [self.fast_ema, self.slow_ema, self.atr]

    def on_bar(self, timestamp, bar, indicators, current_position):
        fast_val = indicators.get_at(self.fast_ema, timestamp)
        slow_val = indicators.get_at(self.slow_ema, timestamp)

        if pd.isna(fast_val) or pd.isna(slow_val):
            return TargetPosition(self.symbol, 0, 0.0)

        direction = 1 if fast_val > slow_val else -1

        # Strength: normalized spread (how far apart the EMAs are)
        spread = abs(fast_val - slow_val) / slow_val if slow_val != 0 else 0
        strength = min(spread * 100, 1.0)  # 1% spread → full conviction

        return TargetPosition(self.symbol, direction, strength)


# ======================================================================
# Legacy interface — Strategy
# ======================================================================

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
