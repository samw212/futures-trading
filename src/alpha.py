"""Alpha model abstraction — pure signal generation.

AlphaModel returns TargetPosition (direction + conviction), NOT orders.
This separates "what to trade" from "how much" (RiskModel) and
"how to execute" (ExecutionModel).

Reference: QSTrader AlphaModel, QuantConnect Insight pattern.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import pandas as pd

from .contracts import ContractSpec
from .factors import Factor


@dataclass
class TargetPosition:
    """What the alpha model wants — direction and conviction, NOT order details.

    Attributes:
        symbol: Contract symbol.
        direction: +1 long, -1 short, 0 flat.
        strength: Signal conviction from 0.0 to 1.0. RiskModel may use this
                  to scale position size.
        metadata: Strategy-specific data (e.g., factor values for logging).
    """
    symbol: str
    direction: int  # +1 long, -1 short, 0 flat
    strength: float = 1.0
    metadata: dict = field(default_factory=dict)


class AlphaModel(ABC):
    """Pure signal generation.  Returns desired position direction, not orders.

    Lifecycle:
      1. Declare indicator dependencies via ``indicators()`` — instances stored
         as attributes so ``on_bar`` can access them without string lookups.
      2. Engine pre-computes all indicators via IndicatorRegistry.
      3. On each bar the engine calls ``on_bar()``; read indicator values from
         the registry by passing the Factor instance (not a string name).
      4. Return a TargetPosition.  Sizing, stops, and order creation happen
         downstream in the RiskModel and ExecutionModel.
    """

    def __init__(self, symbol: str, spec: ContractSpec, params: dict | None = None):
        self.symbol = symbol
        self.spec = spec
        self.params = params or {}

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique strategy identifier."""
        ...

    @abstractmethod
    def indicators(self) -> list[Factor]:
        """Declare indicator dependencies.

        Store each Factor as an instance attribute so ``on_bar`` can
        pass it to ``registry.get()`` without reconstructing column names.
        """
        ...

    @abstractmethod
    def on_bar(
        self,
        timestamp: pd.Timestamp,
        bar: pd.Series,
        indicators: "IndicatorRegistry",
        current_position: int,
    ) -> TargetPosition:
        """Return desired target position.

        Args:
            timestamp: Current bar timestamp.
            bar: OHLCV + factor columns for this bar.
            indicators: Registry for type-safe factor value lookups.
            current_position: Current net position quantity (signed).

        Returns:
            TargetPosition with direction and conviction strength.
        """
        ...


class MultiAssetAlphaModel(ABC):
    """Alpha model that operates across a universe of assets simultaneously.

    Used for cross-sectional strategies (e.g., cross-sectional momentum,
    carry) where position decisions depend on relative ranking across
    the full universe.
    """

    def __init__(self, specs: dict[str, ContractSpec], params: dict | None = None):
        self.specs = specs
        self.params = params or {}

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def indicators(self) -> dict[str, list[Factor]]:
        """Per-symbol indicator dependencies.  ``{"ES": [ATR(20)], ...}``."""
        ...

    @abstractmethod
    def on_bar(
        self,
        timestamp: pd.Timestamp,
        bars: dict[str, pd.Series],
        indicators: dict[str, "IndicatorRegistry"],
        current_positions: dict[str, int],
    ) -> dict[str, TargetPosition]:
        """Return target positions for every symbol in the universe."""
        ...


# Avoid circular import — IndicatorRegistry is used only as a type hint.
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .indicators import IndicatorRegistry
