from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class Signal:
    timestamp: pd.Timestamp
    symbol: str
    direction: int  # +1 long, -1 short, 0 flat
    strength: float = 1.0  # 0.0 to 1.0
    metadata: dict = field(default_factory=dict)


class SignalGenerator(ABC):
    @abstractmethod
    def generate(self, df: pd.DataFrame, symbol: str) -> list[Signal]:
        ...


class ThresholdSignalGenerator(SignalGenerator):
    """Go long when factor > long_threshold, short when < short_threshold."""

    def __init__(
        self,
        factor_col: str,
        long_threshold: float,
        short_threshold: float,
        exit_threshold: float = 0.0,
    ):
        self.factor_col = factor_col
        self.long_threshold = long_threshold
        self.short_threshold = short_threshold
        self.exit_threshold = exit_threshold

    def generate(self, df: pd.DataFrame, symbol: str) -> list[Signal]:
        signals = []
        values = df[self.factor_col]
        for ts, val in values.items():
            if pd.isna(val):
                continue
            if val > self.long_threshold:
                direction = 1
            elif val < self.short_threshold:
                direction = -1
            else:
                direction = 0
            strength = min(abs(val) / max(abs(self.long_threshold), 1e-9), 1.0)
            signals.append(Signal(ts, symbol, direction, strength))
        return signals


class CrossoverSignalGenerator(SignalGenerator):
    """Signal when fast factor crosses above/below slow factor."""

    def __init__(self, fast_col: str, slow_col: str):
        self.fast_col = fast_col
        self.slow_col = slow_col

    def generate(self, df: pd.DataFrame, symbol: str) -> list[Signal]:
        signals = []
        fast = df[self.fast_col]
        slow = df[self.slow_col]
        prev_diff = None
        for ts in df.index:
            f, s = fast[ts], slow[ts]
            if pd.isna(f) or pd.isna(s):
                prev_diff = None
                continue
            diff = f - s
            if prev_diff is not None:
                if prev_diff <= 0 < diff:
                    signals.append(Signal(ts, symbol, 1, 1.0))
                elif prev_diff >= 0 > diff:
                    signals.append(Signal(ts, symbol, -1, 1.0))
            prev_diff = diff
        return signals
