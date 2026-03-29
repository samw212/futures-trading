"""Risk management and position sizing module.

Provides volatility-based position sizing, drawdown control,
trailing stops, and portfolio-level risk overlays.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .contracts import ContractSpec


# ============================================================
# Position Sizing
# ============================================================

def vol_target_weights(
    prices: pd.DataFrame,
    specs: dict[str, ContractSpec],
    target_vol: float = 0.10,
    lookback: int = 63,
) -> pd.DataFrame:
    """Compute volatility-targeting weights for each contract.

    Each contract gets sized so it contributes ~equal dollar volatility.
    weight_i = target_vol / (realized_vol_i * sqrt(252))

    Args:
        prices: DataFrame of close prices (columns = symbols)
        specs: dict of ContractSpec
        target_vol: annualized target volatility per contract (default 10%)
        lookback: rolling window for realized vol estimation

    Returns:
        DataFrame of position scale factors (same shape as prices)
    """
    returns = prices.pct_change()
    rolling_vol = returns.rolling(lookback).std() * np.sqrt(252)

    weights = pd.DataFrame(index=prices.index, columns=prices.columns, dtype=float)
    for sym in prices.columns:
        if sym not in specs:
            weights[sym] = 0.0
            continue
        vol = rolling_vol[sym]
        # Scale factor: target_vol / realized_vol
        # Clip to prevent extreme leverage (0.1x to 5x)
        w = (target_vol / vol).clip(0.1, 5.0)
        w = w.fillna(0.0)
        weights[sym] = w

    return weights


def atr_position_size(
    df: pd.DataFrame,
    spec: ContractSpec,
    capital: float,
    risk_per_trade: float = 0.01,
    atr_period: int = 20,
) -> pd.Series:
    """ATR-based position sizing (Turtle-style).

    num_contracts = (capital * risk_pct) / (ATR * multiplier)

    Args:
        df: OHLCV DataFrame
        spec: ContractSpec
        capital: account equity
        risk_per_trade: fraction of capital to risk per trade (default 1%)
        atr_period: ATR lookback

    Returns:
        Series of position scale factors
    """
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(span=atr_period, adjust=False).mean()

    dollar_risk = capital * risk_per_trade
    dollar_vol_per_contract = atr * spec.multiplier

    # Number of contracts (fractional for backtesting)
    size = dollar_risk / dollar_vol_per_contract
    return size.clip(0.01, 10.0).fillna(0.0)


# ============================================================
# Drawdown Control
# ============================================================

def drawdown_throttle(
    equity: pd.Series,
    positions: pd.Series,
    threshold_half: float = 0.10,
    threshold_flat: float = 0.20,
) -> pd.Series:
    """Reduce position size based on drawdown from equity peak.

    - Drawdown < threshold_half: full position
    - threshold_half <= drawdown < threshold_flat: half position
    - drawdown >= threshold_flat: flat (zero position)

    Args:
        equity: running equity curve
        positions: raw position series
        threshold_half: drawdown level to halve position (default 10%)
        threshold_flat: drawdown level to go flat (default 20%)

    Returns:
        Adjusted position series
    """
    peak = equity.cummax()
    dd = (equity - peak) / peak  # negative values

    scale = pd.Series(1.0, index=equity.index)
    scale[dd <= -threshold_half] = 0.5
    scale[dd <= -threshold_flat] = 0.0

    return positions * scale


def trailing_stop(
    prices: pd.Series,
    positions: pd.Series,
    atr: pd.Series,
    atr_multiple: float = 2.0,
) -> pd.Series:
    """Apply trailing stop-loss based on ATR.

    For long positions: stop at highest price since entry - atr_multiple * ATR
    For short positions: stop at lowest price since entry + atr_multiple * ATR

    Args:
        prices: close prices
        positions: raw position series (+1, -1, 0)
        atr: ATR series
        atr_multiple: stop distance in ATR units (default 2.0)

    Returns:
        Adjusted position series with stops applied
    """
    result = positions.copy()
    in_trade = False
    trade_dir = 0
    extreme_price = 0.0

    for i in range(len(prices)):
        pos = positions.iloc[i]
        price = prices.iloc[i]
        current_atr = atr.iloc[i]

        if pd.isna(current_atr) or current_atr == 0:
            continue

        if pos != 0 and not in_trade:
            # New trade entry
            in_trade = True
            trade_dir = 1 if pos > 0 else -1
            extreme_price = price

        if in_trade:
            if trade_dir == 1:
                extreme_price = max(extreme_price, price)
                stop_level = extreme_price - atr_multiple * current_atr
                if price <= stop_level:
                    result.iloc[i] = 0
                    in_trade = False
            elif trade_dir == -1:
                extreme_price = min(extreme_price, price)
                stop_level = extreme_price + atr_multiple * current_atr
                if price >= stop_level:
                    result.iloc[i] = 0
                    in_trade = False

            # Check if position flipped or went flat
            if pos == 0 or (pos > 0 and trade_dir == -1) or (pos < 0 and trade_dir == 1):
                in_trade = False
                if pos != 0:
                    in_trade = True
                    trade_dir = 1 if pos > 0 else -1
                    extreme_price = price

    return result


# ============================================================
# Portfolio-Level Risk
# ============================================================

def portfolio_vol_target(
    daily_pnl_df: pd.DataFrame,
    target_vol: float = 0.10,
    lookback: int = 63,
    capital: float = 100_000,
) -> pd.Series:
    """Dynamic leverage: scale total portfolio to target volatility.

    Compute rolling portfolio vol, scale all positions by
    target_vol / realized_vol.

    Returns:
        Series of portfolio-level scale factors
    """
    portfolio_pnl = daily_pnl_df.sum(axis=1)
    portfolio_returns = portfolio_pnl / capital
    rolling_vol = portfolio_returns.rolling(lookback).std() * np.sqrt(252)

    scale = (target_vol / rolling_vol).clip(0.2, 3.0).fillna(1.0)
    return scale


def correlation_filter(
    returns_df: pd.DataFrame,
    positions_df: pd.DataFrame,
    max_correlation: float = 0.7,
    lookback: int = 63,
) -> pd.DataFrame:
    """Reduce positions in highly correlated contracts.

    When rolling pairwise correlation exceeds max_correlation,
    reduce the smaller-weight position to zero.

    Returns:
        Adjusted positions DataFrame
    """
    result = positions_df.copy()
    symbols = list(returns_df.columns)

    # Check correlations monthly (for speed)
    monthly_dates = returns_df.resample("ME").last().index

    for date in monthly_dates:
        if date not in returns_df.index:
            continue
        window = returns_df.loc[:date].tail(lookback)
        if len(window) < lookback // 2:
            continue

        corr = window.corr()
        active = [s for s in symbols if s in result.columns
                  and result.loc[date, s] != 0 if date in result.index]

        for i, s1 in enumerate(active):
            for s2 in active[i + 1:]:
                if s1 in corr.columns and s2 in corr.columns:
                    c = abs(corr.loc[s1, s2])
                    if c > max_correlation:
                        # Zero out the one with smaller absolute position
                        next_month = monthly_dates[monthly_dates > date]
                        if len(next_month) > 0:
                            mask = (result.index > date) & (result.index <= next_month[0])
                        else:
                            mask = result.index > date

                        abs1 = abs(result.loc[date, s1]) if date in result.index else 0
                        abs2 = abs(result.loc[date, s2]) if date in result.index else 0
                        if abs1 < abs2:
                            result.loc[mask, s1] = 0
                        else:
                            result.loc[mask, s2] = 0

    return result
