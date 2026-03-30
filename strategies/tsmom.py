"""Time-Series Momentum (TSMOM)

Based on Moskowitz, Ooi & Pedersen (2012).
For each contract: go long if trailing N-bar return > 0, short if < 0.
Position held until signal flips.

Supports both the new AlphaModel interface and the legacy Strategy interface.
"""

from __future__ import annotations

import pandas as pd

from src.alpha import AlphaModel, TargetPosition
from src.contracts import ContractSpec
from src.factors import ATR, Momentum, Factor
from src.indicators import IndicatorRegistry
from src.orders import Order, OrderSide, OrderType
from src.strategy import Strategy


# ======================================================================
# New interface — AlphaModel
# ======================================================================

class TSMOMAlpha(AlphaModel):
    """Time-series momentum as an AlphaModel.

    Signal strength is proportional to the absolute trailing return
    (capped at 1.0), giving the RiskModel a conviction score.
    """

    def __init__(self, symbol: str, spec: ContractSpec, params: dict | None = None):
        super().__init__(symbol, spec, params)
        lookback = self.params.get("lookback", 252)
        self.momentum = Momentum(period=lookback)
        self.atr = ATR(period=20)

    @property
    def name(self) -> str:
        return "tsmom"

    def indicators(self) -> list[Factor]:
        return [self.momentum, self.atr]

    def on_bar(self, timestamp, bar, indicators, current_position):
        mom = indicators.get_at(self.momentum, timestamp)
        if pd.isna(mom):
            return TargetPosition(self.symbol, 0, 0.0)

        direction = 1 if mom > 0 else -1
        strength = min(abs(mom) * 5, 1.0)  # scale: 20% return → full conviction
        return TargetPosition(self.symbol, direction, strength)


# ======================================================================
# Legacy interface — Strategy
# ======================================================================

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
