"""Donchian Channel Breakout (Turtle Trading)

Buy on N-day high breakout, sell on N-day low breakout.
Exit long on M-day low, exit short on M-day high.

Supports both the new AlphaModel interface and the legacy Strategy interface.
"""

from __future__ import annotations

import pandas as pd

from src.alpha import AlphaModel, TargetPosition
from src.contracts import ContractSpec
from src.factors import ATR, DonchianHigh, DonchianLow, Factor
from src.indicators import IndicatorRegistry
from src.orders import Order, OrderSide, OrderType
from src.strategy import Strategy


# ======================================================================
# New interface — AlphaModel
# ======================================================================

class DonchianBreakoutAlpha(AlphaModel):
    """Donchian channel breakout as an AlphaModel."""

    def __init__(self, symbol: str, spec: ContractSpec, params: dict | None = None):
        super().__init__(symbol, spec, params)
        entry = self.params.get("entry_period", 20)
        exit_p = self.params.get("exit_period", 10)
        self.high_entry = DonchianHigh(period=entry)
        self.low_entry = DonchianLow(period=entry)
        self.high_exit = DonchianHigh(period=exit_p)
        self.low_exit = DonchianLow(period=exit_p)
        self.atr = ATR(period=20)

    @property
    def name(self) -> str:
        return "donchian_breakout"

    def indicators(self) -> list[Factor]:
        return [self.high_entry, self.low_entry, self.high_exit,
                self.low_exit, self.atr]

    def on_bar(self, timestamp, bar, indicators, current_position):
        he = indicators.get_at(self.high_entry, timestamp)
        le = indicators.get_at(self.low_entry, timestamp)
        hx = indicators.get_at(self.high_exit, timestamp)
        lx = indicators.get_at(self.low_exit, timestamp)

        if any(pd.isna(v) for v in [he, le, hx, lx]):
            return TargetPosition(self.symbol, 0, 0.0)

        close = bar["close"]

        if current_position == 0:
            if close >= he:
                return TargetPosition(self.symbol, 1, 1.0)
            elif close <= le:
                return TargetPosition(self.symbol, -1, 1.0)
            return TargetPosition(self.symbol, 0, 0.0)
        elif current_position > 0:
            if close <= lx:
                return TargetPosition(self.symbol, 0, 0.0)  # exit long
            return TargetPosition(self.symbol, 1, 1.0)  # hold
        else:
            if close >= hx:
                return TargetPosition(self.symbol, 0, 0.0)  # exit short
            return TargetPosition(self.symbol, -1, 1.0)  # hold


# ======================================================================
# Legacy interface — Strategy
# ======================================================================

class DonchianBreakout(Strategy):

    @property
    def name(self) -> str:
        return "donchian_breakout"

    def get_factors(self) -> list[Factor]:
        entry = self.params.get("entry_period", 20)
        exit_p = self.params.get("exit_period", 10)
        return [
            DonchianHigh(period=entry),
            DonchianLow(period=entry),
            DonchianHigh(period=exit_p),
            DonchianLow(period=exit_p),
            ATR(period=20),
        ]

    def on_bar(self, timestamp, bar, factors) -> list[Order]:
        entry = self.params.get("entry_period", 20)
        exit_p = self.params.get("exit_period", 10)

        high_entry = f"donchian_high_{entry}"
        low_entry = f"donchian_low_{entry}"
        high_exit = f"donchian_high_{exit_p}"
        low_exit = f"donchian_low_{exit_p}"

        for col in [high_entry, low_entry, high_exit, low_exit]:
            if col not in factors.index or pd.isna(factors[col]):
                return []

        close = bar["close"]
        pos = self.portfolio.current_position
        orders = []

        if pos == 0:
            if close >= factors[high_entry]:
                orders.append(Order(timestamp, self.symbol, OrderSide.BUY, OrderType.MARKET, 1))
            elif close <= factors[low_entry]:
                orders.append(Order(timestamp, self.symbol, OrderSide.SELL, OrderType.MARKET, 1))
        elif pos > 0:
            if close <= factors[low_exit]:
                orders.append(Order(timestamp, self.symbol, OrderSide.SELL, OrderType.MARKET, 1))
        elif pos < 0:
            if close >= factors[high_exit]:
                orders.append(Order(timestamp, self.symbol, OrderSide.BUY, OrderType.MARKET, 1))

        return orders
