"""Time-Series Momentum (TSMOM)

Based on Moskowitz, Ooi & Pedersen (2012).
For each contract: go long if trailing 12-month return > 0, short if < 0.
Position: 1 contract, held until signal flips.
"""

from __future__ import annotations

import pandas as pd

from src.factors import ATR, Momentum, Factor
from src.orders import Order, OrderSide, OrderType
from src.strategy import Strategy


class TSMOM(Strategy):

    @property
    def name(self) -> str:
        return "tsmom"

    def get_factors(self) -> list[Factor]:
        lookback = self.params.get("lookback", 252)
        return [Momentum(period=lookback), ATR(period=20)]

    def on_bar(self, timestamp, bar, factors) -> list[Order]:
        lookback = self.params.get("lookback", 252)
        mom_col = f"momentum_{lookback}"

        if mom_col not in factors.index or pd.isna(factors[mom_col]):
            return []

        mom = factors[mom_col]
        pos = self.portfolio.current_position
        orders = []

        target = 1 if mom > 0 else -1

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
