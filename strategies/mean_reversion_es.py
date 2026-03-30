"""Intraday mean-reversion on ES using VWAP z-score.

Logic:
  - Long when z-score < -entry_threshold (price far below VWAP)
  - Short when z-score > +entry_threshold (price far above VWAP)
  - Exit when z-score crosses back through exit_threshold toward 0
  - Max 1 contract position

Tunable parameters:
  - zscore_period (default: 20)
  - entry_threshold (default: 2.0)
  - exit_threshold (default: 0.3)

Supports both the new AlphaModel interface and the legacy Strategy interface.
"""

from __future__ import annotations

import pandas as pd

from src.alpha import AlphaModel, TargetPosition
from src.contracts import ContractSpec
from src.factors import ATR, VWAP, ZScore, Factor
from src.indicators import IndicatorRegistry
from src.orders import Order, OrderSide, OrderType
from src.strategy import Strategy


# ======================================================================
# New interface — AlphaModel (recommended)
# ======================================================================

class MeanReversionESAlpha(AlphaModel):
    """VWAP z-score mean reversion as an AlphaModel.

    Returns TargetPosition with direction only — sizing and order
    creation handled by RiskModel and ExecutionModel downstream.
    """

    def __init__(self, symbol: str, spec: ContractSpec, params: dict | None = None):
        super().__init__(symbol, spec, params)
        period = self.params.get("zscore_period", 20)
        self.zscore = ZScore(period=period)
        self.vwap = VWAP()
        self.atr = ATR(period=14)

    @property
    def name(self) -> str:
        return "mean_reversion_es"

    def indicators(self) -> list[Factor]:
        return [self.vwap, self.zscore, self.atr]

    def on_bar(self, timestamp, bar, indicators, current_position):
        z = indicators.get(self.zscore, bar.name if hasattr(bar, 'name') else None)
        # If accessed by positional index from the engine, bar is a Series
        # with name = positional index. Use get_at for timestamp access.
        if isinstance(z, pd.Series):
            z = z.iloc[-1] if len(z) > 0 else float("nan")
        if pd.isna(z):
            return TargetPosition(self.symbol, 0, 0.0)

        threshold = self.params.get("entry_threshold", 2.0)
        exit_thresh = self.params.get("exit_threshold", 0.3)

        # Entry
        if current_position == 0:
            if z < -threshold:
                return TargetPosition(self.symbol, 1, min(abs(z) / threshold, 1.0))
            elif z > threshold:
                return TargetPosition(self.symbol, -1, min(abs(z) / threshold, 1.0))
            return TargetPosition(self.symbol, 0, 0.0)

        # Exit
        if current_position > 0 and z > -exit_thresh:
            return TargetPosition(self.symbol, 0, 0.0)
        if current_position < 0 and z < exit_thresh:
            return TargetPosition(self.symbol, 0, 0.0)

        # Hold
        direction = 1 if current_position > 0 else -1
        return TargetPosition(self.symbol, direction, 1.0)


# ======================================================================
# Legacy interface — Strategy (backward compatible)
# ======================================================================

class MeanReversionES(Strategy):
    """Intraday mean-reversion on ES using VWAP z-score (legacy interface)."""

    @property
    def name(self) -> str:
        return "mean_reversion_es"

    def get_factors(self) -> list[Factor]:
        return [
            VWAP(),
            ZScore(period=self.params.get("zscore_period", 20)),
            ATR(period=14),
        ]

    def on_bar(self, timestamp, bar, factors) -> list[Order]:
        zscore_col = f"zscore_{self.params.get('zscore_period', 20)}"

        if zscore_col not in factors.index or pd.isna(factors[zscore_col]):
            return []

        zscore = factors[zscore_col]
        pos = self.portfolio.current_position
        threshold = self.params.get("entry_threshold", 2.0)
        exit_thresh = self.params.get("exit_threshold", 0.3)
        orders = []

        if pos == 0:
            if zscore < -threshold:
                orders.append(Order(timestamp, self.symbol, OrderSide.BUY, OrderType.MARKET, 1))
            elif zscore > threshold:
                orders.append(Order(timestamp, self.symbol, OrderSide.SELL, OrderType.MARKET, 1))
        elif pos > 0 and zscore > -exit_thresh:
            orders.append(Order(timestamp, self.symbol, OrderSide.SELL, OrderType.MARKET, 1))
        elif pos < 0 and zscore < exit_thresh:
            orders.append(Order(timestamp, self.symbol, OrderSide.BUY, OrderType.MARKET, 1))

        return orders
