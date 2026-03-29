from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from .contracts import ContractSpec
from .factors import Factor
from .orders import Fill, Order
from .portfolio import Portfolio


class Strategy(ABC):
    """Base class all strategies inherit from.

    Lifecycle per bar:
      1. Engine calls on_bar(timestamp, bar, factors)
      2. Strategy reads state from self.portfolio
      3. Strategy returns list of Orders (or empty list)
    """

    def __init__(self, symbol: str, spec: ContractSpec, params: dict | None = None):
        self.symbol = symbol
        self.spec = spec
        self.params = params or {}
        self.portfolio: Portfolio | None = None  # injected by engine

    @abstractmethod
    def on_bar(
        self,
        timestamp: pd.Timestamp,
        bar: pd.Series,
        factors: pd.Series,
    ) -> list[Order]:
        ...

    def on_fill(self, fill: Fill) -> None:
        """Optional callback when an order is filled."""
        pass

    @abstractmethod
    def get_factors(self) -> list[Factor]:
        """Declare which factors this strategy needs computed."""
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        ...
