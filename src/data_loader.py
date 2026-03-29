from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd


# Yahoo Finance ticker mapping for continuous front-month futures
YAHOO_SYMBOL_MAP = {
    # Equity Index
    "ES": "ES=F",
    "NQ": "NQ=F",
    "YM": "YM=F",
    "RTY": "RTY=F",
    # Energy
    "CL": "CL=F",
    "NG": "NG=F",
    "RB": "RB=F",
    "HO": "HO=F",
    # Metals
    "GC": "GC=F",
    "SI": "SI=F",
    "HG": "HG=F",
    "PL": "PL=F",
    # Bonds / Rates
    "ZB": "ZB=F",
    "ZN": "ZN=F",
    "ZF": "ZF=F",
    "ZT": "ZT=F",
    # Agriculture
    "ZC": "ZC=F",
    "ZS": "ZS=F",
    "ZW": "ZW=F",
    "ZL": "ZL=F",
    "CT": "CT=F",
    "KC": "KC=F",
    "SB": "SB=F",
    "CC": "CC=F",
    # FX
    "EUR": "6E=F",
    "JPY": "6J=F",
    "GBP": "6B=F",
    "AUD": "6A=F",
}


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize any OHLCV DataFrame to standard format."""
    df = df.copy()
    # Standardize column names
    col_map = {}
    for c in df.columns:
        cl = c.lower().strip()
        if cl in ("open", "high", "low", "close", "volume"):
            col_map[c] = cl
        elif "open" in cl:
            col_map[c] = "open"
        elif "high" in cl:
            col_map[c] = "high"
        elif "low" in cl:
            col_map[c] = "low"
        elif "close" in cl:
            col_map[c] = "close"
        elif "vol" in cl:
            col_map[c] = "volume"
    df = df.rename(columns=col_map)

    required = ["open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df[required]

    # Ensure datetime index
    if not isinstance(df.index, pd.DatetimeIndex):
        if "datetime" in df.columns:
            df.index = pd.to_datetime(df["datetime"])
            df = df.drop(columns=["datetime"])
        elif "date" in df.columns:
            df.index = pd.to_datetime(df["date"])
            df = df.drop(columns=["date"])
        else:
            df.index = pd.to_datetime(df.index)
    df.index.name = "datetime"

    # UTC if no timezone
    if df.index.tz is None:
        df = df.tz_localize("UTC")
    else:
        df = df.tz_convert("UTC")

    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")]
    df = df.dropna(subset=["open", "high", "low", "close"])

    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


class DataSource(ABC):
    @abstractmethod
    def fetch(
        self,
        symbol: str,
        start: str,
        end: str,
        interval: str = "5m",
    ) -> pd.DataFrame:
        ...


class YahooFuturesLoader(DataSource):
    """Load futures data from Yahoo Finance."""

    def fetch(
        self,
        symbol: str,
        start: str,
        end: str,
        interval: str = "5m",
    ) -> pd.DataFrame:
        import yfinance as yf

        ticker = YAHOO_SYMBOL_MAP.get(symbol, f"{symbol}=F")
        df = yf.download(
            ticker,
            start=start,
            end=end,
            interval=interval,
            auto_adjust=True,
            progress=False,
        )
        if df.empty:
            raise ValueError(
                f"No data returned from Yahoo for {ticker} "
                f"({start} to {end}, interval={interval})"
            )
        # yfinance may return MultiIndex columns with single ticker
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel("Ticker")
        return _normalize(df)


class CSVLoader(DataSource):
    """Load from CSV files. Expects datetime column or datetime index."""

    def __init__(self, data_dir: str | Path = "data/raw"):
        self.data_dir = Path(data_dir)

    def fetch(
        self,
        symbol: str,
        start: str,
        end: str,
        interval: str = "5m",
    ) -> pd.DataFrame:
        # Try common naming patterns
        candidates = [
            self.data_dir / f"{symbol}.csv",
            self.data_dir / f"{symbol}_{interval}.csv",
            self.data_dir / f"{symbol.lower()}.csv",
        ]
        path = None
        for c in candidates:
            if c.exists():
                path = c
                break
        if path is None:
            raise FileNotFoundError(
                f"No CSV file found for {symbol} in {self.data_dir}. "
                f"Tried: {[str(c) for c in candidates]}"
            )

        df = pd.read_csv(path, parse_dates=True, index_col=0)
        df = _normalize(df)
        return df.loc[start:end]


class ParquetLoader(DataSource):
    """Load from Parquet files."""

    def __init__(self, data_dir: str | Path = "data/raw"):
        self.data_dir = Path(data_dir)

    def fetch(
        self,
        symbol: str,
        start: str,
        end: str,
        interval: str = "5m",
    ) -> pd.DataFrame:
        candidates = [
            self.data_dir / f"{symbol}.parquet",
            self.data_dir / f"{symbol}_{interval}.parquet",
            self.data_dir / f"{symbol.lower()}.parquet",
        ]
        path = None
        for c in candidates:
            if c.exists():
                path = c
                break
        if path is None:
            raise FileNotFoundError(
                f"No Parquet file found for {symbol} in {self.data_dir}. "
                f"Tried: {[str(c) for c in candidates]}"
            )

        df = pd.read_parquet(path)
        df = _normalize(df)
        return df.loc[start:end]


_SOURCES: dict[str, type[DataSource]] = {
    "yahoo": YahooFuturesLoader,
    "csv": CSVLoader,
    "parquet": ParquetLoader,
}


def load_data(
    symbol: str,
    start: str,
    end: str,
    source: str = "yahoo",
    interval: str = "5m",
    **kwargs,
) -> pd.DataFrame:
    """Convenience function to load and normalize futures data."""
    if source not in _SOURCES:
        raise ValueError(f"Unknown source: {source}. Available: {list(_SOURCES.keys())}")
    loader = _SOURCES[source](**kwargs)
    return loader.fetch(symbol, start, end, interval=interval)
