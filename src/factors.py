from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class Factor(ABC):
    """Base class for all alpha factors."""

    def __init__(self, **params):
        self.params = params

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def compute(self, df: pd.DataFrame) -> pd.Series:
        ...

    def __repr__(self) -> str:
        param_str = ", ".join(f"{k}={v}" for k, v in self.params.items())
        return f"{self.__class__.__name__}({param_str})"


# ---------------------------------------------------------------------------
# Built-in factors
# ---------------------------------------------------------------------------

class SMA(Factor):
    def __init__(self, period: int = 20, column: str = "close"):
        super().__init__(period=period, column=column)
        self.period = period
        self.column = column

    @property
    def name(self) -> str:
        return f"sma_{self.period}"

    def compute(self, df: pd.DataFrame) -> pd.Series:
        return df[self.column].rolling(self.period).mean()


class EMA(Factor):
    def __init__(self, period: int = 20, column: str = "close"):
        super().__init__(period=period, column=column)
        self.period = period
        self.column = column

    @property
    def name(self) -> str:
        return f"ema_{self.period}"

    def compute(self, df: pd.DataFrame) -> pd.Series:
        return df[self.column].ewm(span=self.period, adjust=False).mean()


class RSI(Factor):
    def __init__(self, period: int = 14):
        super().__init__(period=period)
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


class ATR(Factor):
    def __init__(self, period: int = 14):
        super().__init__(period=period)
        self.period = period

    @property
    def name(self) -> str:
        return f"atr_{self.period}"

    def compute(self, df: pd.DataFrame) -> pd.Series:
        high = df["high"]
        low = df["low"]
        prev_close = df["close"].shift(1)
        tr = pd.concat(
            [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
            axis=1,
        ).max(axis=1)
        return tr.ewm(span=self.period, adjust=False).mean()


class VWAP(Factor):
    """Session VWAP. Resets at each new trading date."""

    def __init__(self):
        super().__init__()

    @property
    def name(self) -> str:
        return "vwap"

    def compute(self, df: pd.DataFrame) -> pd.Series:
        typical = (df["high"] + df["low"] + df["close"]) / 3
        vol = df["volume"].replace(0, np.nan)
        tp_vol = typical * vol

        # Group by date for daily reset
        dates = df.index.date
        cum_tp_vol = tp_vol.groupby(dates).cumsum()
        cum_vol = vol.groupby(dates).cumsum()
        vwap = cum_tp_vol / cum_vol
        return vwap.fillna(typical)


class BollingerBands(Factor):
    """Returns the Bollinger Band width (upper - lower) / middle."""

    def __init__(self, period: int = 20, num_std: float = 2.0):
        super().__init__(period=period, num_std=num_std)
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


class ZScore(Factor):
    """Rolling z-score of close price relative to its moving average."""

    def __init__(self, period: int = 20):
        super().__init__(period=period)
        self.period = period

    @property
    def name(self) -> str:
        return f"zscore_{self.period}"

    def compute(self, df: pd.DataFrame) -> pd.Series:
        close = df["close"]
        mean = close.rolling(self.period).mean()
        std = close.rolling(self.period).std()
        return (close - mean) / std


class Momentum(Factor):
    """Simple price momentum (return over N bars)."""

    def __init__(self, period: int = 10):
        super().__init__(period=period)
        self.period = period

    @property
    def name(self) -> str:
        return f"momentum_{self.period}"

    def compute(self, df: pd.DataFrame) -> pd.Series:
        return df["close"].pct_change(self.period)


class DonchianHigh(Factor):
    """Highest high over N periods."""

    def __init__(self, period: int = 20):
        super().__init__(period=period)
        self.period = period

    @property
    def name(self) -> str:
        return f"donchian_high_{self.period}"

    def compute(self, df: pd.DataFrame) -> pd.Series:
        return df["high"].rolling(self.period).max()


class DonchianLow(Factor):
    """Lowest low over N periods."""

    def __init__(self, period: int = 20):
        super().__init__(period=period)
        self.period = period

    @property
    def name(self) -> str:
        return f"donchian_low_{self.period}"

    def compute(self, df: pd.DataFrame) -> pd.Series:
        return df["low"].rolling(self.period).min()


class RealizedVol(Factor):
    """Annualized realized volatility from daily returns."""

    def __init__(self, period: int = 63):
        super().__init__(period=period)
        self.period = period

    @property
    def name(self) -> str:
        return f"realized_vol_{self.period}"

    def compute(self, df: pd.DataFrame) -> pd.Series:
        returns = df["close"].pct_change()
        return returns.rolling(self.period).std() * np.sqrt(252)


class MACD(Factor):
    """MACD histogram (fast EMA - slow EMA - signal)."""

    def __init__(self, fast: int = 12, slow: int = 26, signal: int = 9):
        super().__init__(fast=fast, slow=slow, signal=signal)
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


# ---------------------------------------------------------------------------
# Factor pipeline
# ---------------------------------------------------------------------------

class FactorPipeline:
    """Computes multiple factors and merges into a single DataFrame."""

    def __init__(self, factors: list[Factor]):
        self.factors = factors

    def compute_all(self, df: pd.DataFrame) -> pd.DataFrame:
        result = df.copy()
        for factor in self.factors:
            result[factor.name] = factor.compute(df)
        return result
