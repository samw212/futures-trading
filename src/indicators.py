"""Technical indicators computed on OHLCV DataFrames.

Each Indicator is a standalone callable: takes a DataFrame, returns a Series.
Strategies hold Indicator instances as attributes and access values through
the IndicatorBook that the engine passes each bar.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


# ======================================================================
# Base class
# ======================================================================

class Indicator(ABC):
    """Compute a single derived series from OHLCV data."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique column name for this indicator (e.g. 'zscore_20')."""
        ...

    @abstractmethod
    def compute(self, df: pd.DataFrame) -> pd.Series:
        """Return a Series aligned with *df*'s index."""
        ...

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name!r})"


# ======================================================================
# IndicatorBook — typed access, no string coupling
# ======================================================================

class IndicatorBook:
    """Pre-computed indicator values for the whole DataFrame.

    Strategies access values by passing the *Indicator instance* they
    declared, not a string column name.  This eliminates the old
    ``factors[f"zscore_{period}"]`` pattern.
    """

    def __init__(self, df: pd.DataFrame, indicators: list[Indicator]):
        self._df = df.copy()
        self._name_map: dict[str, Indicator] = {}
        for ind in indicators:
            col = ind.name
            if col not in self._df.columns:
                self._df[col] = ind.compute(df)
            self._name_map[col] = ind

    # -- per-bar access (used inside the engine loop) --

    def get(self, indicator: Indicator, bar_idx: int) -> float:
        """Return the indicator value at positional index *bar_idx*."""
        return self._df[indicator.name].iloc[bar_idx]

    # -- whole-series access (useful for vectorised strategies) --

    def series(self, indicator: Indicator) -> pd.Series:
        return self._df[indicator.name]

    # -- bar access --

    def bar(self, idx: int) -> pd.Series:
        """Return the full row (OHLCV + indicators) at positional index."""
        return self._df.iloc[idx]

    @property
    def timestamps(self) -> pd.DatetimeIndex:
        return self._df.index

    def __len__(self) -> int:
        return len(self._df)

    @property
    def df(self) -> pd.DataFrame:
        return self._df


# ======================================================================
# Built-in indicators
# ======================================================================

class SMA(Indicator):
    def __init__(self, period: int = 20, column: str = "close"):
        self.period = period
        self.column = column

    @property
    def name(self) -> str:
        return f"sma_{self.period}"

    def compute(self, df: pd.DataFrame) -> pd.Series:
        return df[self.column].rolling(self.period).mean()


class EMA(Indicator):
    def __init__(self, period: int = 20, column: str = "close"):
        self.period = period
        self.column = column

    @property
    def name(self) -> str:
        return f"ema_{self.period}"

    def compute(self, df: pd.DataFrame) -> pd.Series:
        return df[self.column].ewm(span=self.period, adjust=False).mean()


class RSI(Indicator):
    def __init__(self, period: int = 14):
        self.period = period

    @property
    def name(self) -> str:
        return f"rsi_{self.period}"

    def compute(self, df: pd.DataFrame) -> pd.Series:
        delta = df["close"].diff()
        gain = delta.clip(lower=0)
        loss = (-delta).clip(lower=0)
        avg_gain = gain.ewm(alpha=1 / self.period, min_periods=self.period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / self.period, min_periods=self.period, adjust=False).mean()
        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))


class ATR(Indicator):
    def __init__(self, period: int = 14):
        self.period = period

    @property
    def name(self) -> str:
        return f"atr_{self.period}"

    def compute(self, df: pd.DataFrame) -> pd.Series:
        high, low = df["high"], df["low"]
        prev_close = df["close"].shift(1)
        tr = pd.concat(
            [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
            axis=1,
        ).max(axis=1)
        return tr.ewm(span=self.period, adjust=False).mean()


class VWAP(Indicator):
    """Session VWAP — resets each calendar date."""

    @property
    def name(self) -> str:
        return "vwap"

    def compute(self, df: pd.DataFrame) -> pd.Series:
        typical = (df["high"] + df["low"] + df["close"]) / 3
        vol = df["volume"].replace(0, np.nan)
        tp_vol = typical * vol
        dates = df.index.date
        cum_tp_vol = tp_vol.groupby(dates).cumsum()
        cum_vol = vol.groupby(dates).cumsum()
        return (cum_tp_vol / cum_vol).fillna(typical)


class ZScore(Indicator):
    """Rolling z-score of close vs its moving average."""

    def __init__(self, period: int = 20):
        self.period = period

    @property
    def name(self) -> str:
        return f"zscore_{self.period}"

    def compute(self, df: pd.DataFrame) -> pd.Series:
        close = df["close"]
        mean = close.rolling(self.period).mean()
        std = close.rolling(self.period).std()
        return (close - mean) / std


class BollingerWidth(Indicator):
    def __init__(self, period: int = 20, num_std: float = 2.0):
        self.period = period
        self.num_std = num_std

    @property
    def name(self) -> str:
        return f"bb_width_{self.period}"

    def compute(self, df: pd.DataFrame) -> pd.Series:
        sma = df["close"].rolling(self.period).mean()
        std = df["close"].rolling(self.period).std()
        upper = sma + self.num_std * std
        lower = sma - self.num_std * std
        return (upper - lower) / sma


class Momentum(Indicator):
    def __init__(self, period: int = 10):
        self.period = period

    @property
    def name(self) -> str:
        return f"momentum_{self.period}"

    def compute(self, df: pd.DataFrame) -> pd.Series:
        return df["close"].pct_change(self.period)


class DonchianHigh(Indicator):
    def __init__(self, period: int = 20):
        self.period = period

    @property
    def name(self) -> str:
        return f"donchian_high_{self.period}"

    def compute(self, df: pd.DataFrame) -> pd.Series:
        return df["high"].rolling(self.period).max()


class DonchianLow(Indicator):
    def __init__(self, period: int = 20):
        self.period = period

    @property
    def name(self) -> str:
        return f"donchian_low_{self.period}"

    def compute(self, df: pd.DataFrame) -> pd.Series:
        return df["low"].rolling(self.period).min()


class MACD(Indicator):
    def __init__(self, fast: int = 12, slow: int = 26, signal: int = 9):
        self.fast = fast
        self.slow = slow
        self.signal_period = signal

    @property
    def name(self) -> str:
        return "macd_hist"

    def compute(self, df: pd.DataFrame) -> pd.Series:
        fast_ema = df["close"].ewm(span=self.fast, adjust=False).mean()
        slow_ema = df["close"].ewm(span=self.slow, adjust=False).mean()
        macd_line = fast_ema - slow_ema
        signal_line = macd_line.ewm(span=self.signal_period, adjust=False).mean()
        return macd_line - signal_line
