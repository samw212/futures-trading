"""VWAP z-score mean reversion on ES.

Entry: long when z-score < -threshold, short when > +threshold.
Exit:  when z-score reverts toward 0 past exit_threshold.
Max 1 contract.

Parameters:
  zscore_period    (default 20)
  entry_threshold  (default 2.0)
  exit_threshold   (default 0.3)
"""

from __future__ import annotations

import pandas as pd

from src.contracts import ContractSpec
from src.indicators import ATR, VWAP, Indicator, ZScore
from src.strategy import AlphaModel, TargetPosition


class MeanReversionES(AlphaModel):

    def __init__(self, symbol: str, spec: ContractSpec, params: dict | None = None):
        super().__init__(symbol, spec, params)
        period = self.params.get("zscore_period", 20)
        self.zscore = ZScore(period=period)
        self.vwap = VWAP()
        self.atr = ATR(period=14)

    @property
    def name(self) -> str:
        return "mean_reversion_es"

    def indicators(self) -> list[Indicator]:
        return [self.vwap, self.zscore, self.atr]

    def on_bar(self, timestamp, bar, book, bar_idx, position):
        z = book.get(self.zscore, bar_idx)
        if pd.isna(z):
            return TargetPosition(self.symbol, 0)

        threshold = self.params.get("entry_threshold", 2.0)
        exit_thresh = self.params.get("exit_threshold", 0.3)

        # Entry
        if position == 0:
            if z < -threshold:
                return TargetPosition(self.symbol, 1, min(abs(z) / threshold, 1.0))
            if z > threshold:
                return TargetPosition(self.symbol, -1, min(abs(z) / threshold, 1.0))
            return TargetPosition(self.symbol, 0)

        # Exit
        if position > 0 and z > -exit_thresh:
            return TargetPosition(self.symbol, 0)
        if position < 0 and z < exit_thresh:
            return TargetPosition(self.symbol, 0)

        # Hold
        return TargetPosition(self.symbol, 1 if position > 0 else -1)
