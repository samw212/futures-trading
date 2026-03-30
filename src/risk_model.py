"""Risk model abstraction — position sizing, stops, and drawdown control.

Sits between AlphaModel (direction) and ExecutionModel (orders).
Takes a TargetPosition and returns a SizedPosition with concrete
quantity and optional stop price.

Reference: QSTrader RiskModel, QuantConnect RiskManagementModel,
Backtrader Sizer.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .alpha import TargetPosition
from .contracts import ContractSpec


@dataclass
class SizedPosition:
    """Target position after risk adjustment — has a concrete quantity.

    Attributes:
        symbol: Contract symbol.
        direction: +1 long, -1 short, 0 flat.
        target_quantity: Desired number of contracts (fractional allowed;
                         rounded at execution time).
        stop_price: Optional protective stop level.
        metadata: Carry-through from alpha + risk-specific info.
    """
    symbol: str
    direction: int
    target_quantity: float
    stop_price: float | None = None
    metadata: dict = field(default_factory=dict)


class RiskModel(ABC):
    """Adjusts alpha targets for position sizing, stops, and portfolio risk."""

    @abstractmethod
    def adjust(
        self,
        target: TargetPosition,
        bar: pd.Series,
        current_position: int,
        equity: float,
        spec: ContractSpec,
    ) -> SizedPosition:
        """Transform a directional signal into a sized position.

        Args:
            target: Alpha model's desired direction + conviction.
            bar: Current bar OHLCV + factor values.
            current_position: Current signed position quantity.
            equity: Current portfolio equity.
            spec: Contract specifications (multiplier, tick, etc.).

        Returns:
            SizedPosition with concrete quantity and optional stop.
        """
        ...

    def reset(self) -> None:
        """Reset any internal state (called at start of each backtest)."""
        pass


# ======================================================================
# Built-in risk models
# ======================================================================


class NullRiskModel(RiskModel):
    """No risk adjustment — 1 contract in signal direction.

    Reproduces the current framework behavior where strategies
    hardcode ``quantity=1``.
    """

    def adjust(self, target, bar, current_position, equity, spec):
        return SizedPosition(
            symbol=target.symbol,
            direction=target.direction,
            target_quantity=1.0 if target.direction != 0 else 0.0,
        )


class ATRSizingRiskModel(RiskModel):
    """ATR-based position sizing (Turtle-style).

    ``num_contracts = (equity × risk_pct) / (ATR × multiplier)``

    Optionally applies:
      - Trailing stop at ``atr_stop_mult × ATR`` from extreme price.
      - Drawdown throttle that halves at ``dd_half`` and flattens at ``dd_flat``.
      - Signal strength scaling (alpha conviction multiplied in).
    """

    def __init__(
        self,
        risk_per_trade: float = 0.01,
        atr_column: str = "atr_20",
        atr_stop_mult: float | None = None,
        dd_half: float | None = None,
        dd_flat: float | None = None,
    ):
        self.risk_per_trade = risk_per_trade
        self.atr_column = atr_column
        self.atr_stop_mult = atr_stop_mult
        self.dd_half = dd_half
        self.dd_flat = dd_flat

        # Trailing-stop state
        self._extreme_price: float = 0.0
        self._in_trade: bool = False
        self._trade_dir: int = 0

        # Drawdown state
        self._peak_equity: float = 0.0

    def reset(self) -> None:
        self._extreme_price = 0.0
        self._in_trade = False
        self._trade_dir = 0
        self._peak_equity = 0.0

    def adjust(self, target, bar, current_position, equity, spec):
        atr = bar.get(self.atr_column, np.nan)
        if pd.isna(atr) or atr <= 0:
            return SizedPosition(target.symbol, 0, 0.0)

        # --- ATR position sizing ---
        dollar_risk = equity * self.risk_per_trade
        dollar_vol = atr * spec.multiplier
        raw_qty = dollar_risk / dollar_vol
        qty = np.clip(raw_qty, 0.01, 10.0)

        # Scale by signal strength (conviction)
        qty *= target.strength

        # --- Drawdown throttle ---
        if self.dd_half is not None:
            self._peak_equity = max(self._peak_equity, equity)
            if self._peak_equity > 0:
                dd = (equity - self._peak_equity) / self._peak_equity
                if self.dd_flat is not None and dd <= -self.dd_flat:
                    qty = 0.0
                elif dd <= -self.dd_half:
                    qty *= 0.5

        # --- Trailing stop ---
        stop_price = None
        if self.atr_stop_mult is not None and target.direction != 0:
            price = bar["close"]
            stop_price = self._update_trailing_stop(
                price, target.direction, atr,
            )

        return SizedPosition(
            symbol=target.symbol,
            direction=target.direction,
            target_quantity=qty if target.direction != 0 else 0.0,
            stop_price=stop_price,
        )

    def _update_trailing_stop(
        self, price: float, direction: int, atr: float,
    ) -> float | None:
        """Update trailing stop state, return current stop level."""
        if not self._in_trade or self._trade_dir != direction:
            # New trade or direction flip
            self._in_trade = True
            self._trade_dir = direction
            self._extreme_price = price

        if direction == 1:
            self._extreme_price = max(self._extreme_price, price)
            stop = self._extreme_price - self.atr_stop_mult * atr
            if price <= stop:
                self._in_trade = False
                return None  # stopped out — signal flat
            return stop
        else:
            self._extreme_price = min(self._extreme_price, price)
            stop = self._extreme_price + self.atr_stop_mult * atr
            if price >= stop:
                self._in_trade = False
                return None
            return stop


class CompositeRiskModel(RiskModel):
    """Chain multiple risk models sequentially.

    Each model's output becomes the next model's input (re-wrapped as
    a TargetPosition with the sized quantity as strength).
    """

    def __init__(self, models: list[RiskModel]):
        self.models = models

    def reset(self) -> None:
        for m in self.models:
            m.reset()

    def adjust(self, target, bar, current_position, equity, spec):
        sized = None
        for model in self.models:
            sized = model.adjust(target, bar, current_position, equity, spec)
            # Feed output as input to next model
            target = TargetPosition(
                symbol=sized.symbol,
                direction=sized.direction,
                strength=sized.target_quantity,  # carry quantity forward
                metadata=sized.metadata,
            )
        return sized
