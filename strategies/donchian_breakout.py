"""Donchian Channel Breakout (Turtle Trading)

Buy on 20-day high breakout, sell on 20-day low breakout.
Exit long on 10-day low, exit short on 10-day high.
Position: 1 contract.
"""

from __future__ import annotations

import pandas as pd

from src.factors import ATR, DonchianHigh, DonchianLow, Factor
from src.orders import Order, OrderSide, OrderType
from src.strategy import Strategy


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
            # Entry: breakout above 20-day high
            if close >= factors[high_entry]:
                orders.append(Order(timestamp, self.symbol, OrderSide.BUY, OrderType.MARKET, 1))
            # Entry: breakdown below 20-day low
            elif close <= factors[low_entry]:
                orders.append(Order(timestamp, self.symbol, OrderSide.SELL, OrderType.MARKET, 1))
        elif pos > 0:
            # Exit long on 10-day low
            if close <= factors[low_exit]:
                orders.append(Order(timestamp, self.symbol, OrderSide.SELL, OrderType.MARKET, 1))
        elif pos < 0:
            # Exit short on 10-day high
            if close >= factors[high_exit]:
                orders.append(Order(timestamp, self.symbol, OrderSide.BUY, OrderType.MARKET, 1))

        return orders
