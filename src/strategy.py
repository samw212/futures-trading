"""Strategy interface — the only thing users implement.

An AlphaModel answers ONE question per bar: "what position do I want?"
It returns a TargetPosition (direction + strength).  It does NOT decide
quantity, order type, or risk — those are the engine's job.

Data flow:
  Engine calls  alpha.on_bar(ts, bar, book, position)
  Alpha reads   book.get(self.my_indicator, bar_idx)
  Alpha returns TargetPosition(symbol, direction, strength)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import pandas as pd

from .contracts import ContractSpec
from .indicators import Indicator


# ======================================================================
# What the alpha returns
# ======================================================================

@dataclass(frozen=True)
class TargetPosition:
    """Desired position from the alpha model — direction only, no sizing.

    direction:  +1 long, -1 short, 0 flat
    strength:   0.0–1.0 conviction (optional, used by risk models)
    """
    symbol: str
    direction: int          # +1, -1, or 0
    strength: float = 1.0   # 0.0 to 1.0


# ======================================================================
# Alpha model ABC
# ======================================================================

class AlphaModel(ABC):
    """Base class for all strategies.

    Subclasses implement three things:
      - ``name``        — identifier string
      - ``indicators()`` — list of Indicator instances this strategy needs
      - ``on_bar()``    — read indicators + position, return TargetPosition
    """

    def __init__(self, symbol: str, spec: ContractSpec, params: dict | None = None):
        self.symbol = symbol
        self.spec = spec
        self.params = params or {}

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def indicators(self) -> list[Indicator]:
        """Declare which indicators the engine should pre-compute.

        Store each Indicator as an instance attribute so you can pass it
        to ``book.get(self.my_indicator, bar_idx)`` inside on_bar.
        """
        ...

    @abstractmethod
    def on_bar(
        self,
        timestamp: pd.Timestamp,
        bar: pd.Series,
        book: "IndicatorBook",       # noqa: F821 — forward ref
        bar_idx: int,
        position: int,
    ) -> TargetPosition:
        """Called once per bar.  Return the desired target position.

        Args:
            timestamp: bar timestamp
            bar:       Series with open/high/low/close/volume + indicator cols
            book:      IndicatorBook for typed indicator access
            bar_idx:   positional index of this bar in the book
            position:  current net position (positive=long, negative=short)

        Returns:
            TargetPosition with direction and strength.
        """
        ...
