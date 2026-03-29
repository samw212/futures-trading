#!/usr/bin/env python3
"""Download maximum available history for all major US futures from Yahoo Finance.

Yahoo Finance data limits by interval:
  - 1d:  max history (typically 20+ years for liquid contracts)
  - 1h:  730 days
  - 5m:  60 days
  - 1m:  7 days

This script downloads daily data (maximum history) and also grabs recent
intraday data at 1h and 5m intervals for short-term strategy research.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import time
import pandas as pd
import yfinance as yf

DATA_DIR = Path("data/raw")
DATA_DIR.mkdir(parents=True, exist_ok=True)

# All major US futures
FUTURES = {
    # Equity Index
    "ES": ("ES=F", "E-mini S&P 500"),
    "NQ": ("NQ=F", "E-mini Nasdaq 100"),
    "YM": ("YM=F", "E-mini Dow"),
    "RTY": ("RTY=F", "E-mini Russell 2000"),
    # Energy
    "CL": ("CL=F", "Crude Oil WTI"),
    "NG": ("NG=F", "Natural Gas"),
    "RB": ("RB=F", "RBOB Gasoline"),
    "HO": ("HO=F", "Heating Oil"),
    # Metals
    "GC": ("GC=F", "Gold"),
    "SI": ("SI=F", "Silver"),
    "HG": ("HG=F", "Copper"),
    "PL": ("PL=F", "Platinum"),
    # Bonds / Rates
    "ZB": ("ZB=F", "30-Year T-Bond"),
    "ZN": ("ZN=F", "10-Year T-Note"),
    "ZF": ("ZF=F", "5-Year T-Note"),
    "ZT": ("ZT=F", "2-Year T-Note"),
    # Agriculture
    "ZC": ("ZC=F", "Corn"),
    "ZS": ("ZS=F", "Soybeans"),
    "ZW": ("ZW=F", "Wheat"),
    "ZL": ("ZL=F", "Soybean Oil"),
    "CT": ("CT=F", "Cotton"),
    "KC": ("KC=F", "Coffee"),
    "SB": ("SB=F", "Sugar"),
    "CC": ("CC=F", "Cocoa"),
    # FX
    "EUR": ("6E=F", "Euro FX"),
    "JPY": ("6J=F", "Japanese Yen"),
    "GBP": ("6B=F", "British Pound"),
    "AUD": ("6A=F", "Australian Dollar"),
}

INTERVALS = [
    ("1d", "max"),     # daily: full history
    ("1h", "730d"),    # hourly: 2 years
    ("5m", "60d"),     # 5-min: 60 days
]


def download_symbol(symbol: str, yticker: str, name: str) -> dict:
    """Download all intervals for one symbol. Returns row counts."""
    results = {}
    for interval, period in INTERVALS:
        fname = f"{symbol}_{interval}.parquet"
        fpath = DATA_DIR / fname

        try:
            df = yf.download(yticker, period=period, interval=interval,
                             auto_adjust=True, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.droplevel("Ticker")

            if df.empty:
                results[interval] = 0
                continue

            # Normalize columns
            df.columns = [c.lower() for c in df.columns]
            df.index.name = "datetime"
            df = df[["open", "high", "low", "close", "volume"]]
            df = df.dropna(subset=["open", "high", "low", "close"])
            df = df[~df.index.duplicated(keep="first")]
            df = df.sort_index()

            df.to_parquet(fpath)
            results[interval] = len(df)
        except Exception as e:
            results[interval] = f"ERR: {e}"

        time.sleep(0.3)  # rate limit

    return results


def main():
    print("=" * 80)
    print("  FUTURES DATA DOWNLOAD — Yahoo Finance")
    print("=" * 80)
    print(f"  Symbols: {len(FUTURES)}")
    print(f"  Intervals: {', '.join(i for i, _ in INTERVALS)}")
    print(f"  Output: {DATA_DIR.resolve()}")
    print("=" * 80)

    header = f"{'#':>3}  {'Sym':<6} {'Name':<22} {'Daily':>10} {'Hourly':>10} {'5min':>10}"
    print(f"\n{header}")
    print("-" * len(header))

    summary = []
    for idx, (symbol, (yticker, name)) in enumerate(FUTURES.items(), 1):
        results = download_symbol(symbol, yticker, name)

        daily = results.get("1d", 0)
        hourly = results.get("1h", 0)
        fivemin = results.get("5m", 0)

        def fmt(v):
            return f"{v:,}" if isinstance(v, int) and v > 0 else str(v) if v else "—"

        print(f"{idx:>3}  {symbol:<6} {name:<22} {fmt(daily):>10} {fmt(hourly):>10} {fmt(fivemin):>10}")
        summary.append({
            "symbol": symbol,
            "name": name,
            "yahoo_ticker": yticker,
            "daily_bars": daily if isinstance(daily, int) else 0,
            "hourly_bars": hourly if isinstance(hourly, int) else 0,
            "5min_bars": fivemin if isinstance(fivemin, int) else 0,
        })

    # Save manifest
    manifest = pd.DataFrame(summary)
    manifest.to_csv(DATA_DIR / "manifest.csv", index=False)

    print(f"\n{'=' * 80}")
    total_files = sum(1 for _ in DATA_DIR.glob("*.parquet"))
    total_size_mb = sum(f.stat().st_size for f in DATA_DIR.glob("*.parquet")) / 1e6
    print(f"  Done. {total_files} files, {total_size_mb:.1f} MB total")
    print(f"  Manifest: {DATA_DIR / 'manifest.csv'}")
    print(f"{'=' * 80}")


if __name__ == "__main__":
    main()
