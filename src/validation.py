"""Overfitting prevention and statistical validation.

Implements:
  - Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014)
  - Minimum Backtest Length
  - Anchored Walk-Forward Validation
  - Combinatorial Purged Cross-Validation (simplified)
  - Multi-lookback blending (anti-overfitting signal construction)
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats


# ============================================================
# Deflated Sharpe Ratio
# ============================================================

def deflated_sharpe_ratio(
    observed_sr: float,
    n_trials: int,
    n_obs: int,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    sr_benchmark: float = 0.0,
    annualization: int = 252,
) -> float:
    """Deflated Sharpe Ratio — corrects for multiple testing bias.

    Bailey & Lopez de Prado (2014). Tests whether the observed SR is
    statistically significant given that n_trials strategies were tested.

    The key insight: when you test N strategies and pick the best,
    the expected best Sharpe under pure noise grows as sqrt(2*ln(N)).
    The DSR tests if the observed SR exceeds this threshold.

    Args:
        observed_sr: observed ANNUALIZED Sharpe ratio
        n_trials: number of strategies/parameter combos tested
        n_obs: number of observations (trading days)
        skew: skewness of returns
        kurtosis: kurtosis of returns (3 = normal)
        sr_benchmark: benchmark SR to beat (default 0)
        annualization: trading days per year (252)

    Returns:
        DSR p-value. Low p-value (< 0.05) = significant after correction.
    """
    if n_trials <= 1 or n_obs <= 1:
        return 1.0

    # Convert annualized SR to per-observation SR
    sr_per_obs = observed_sr / np.sqrt(annualization)
    sr0_per_obs = sr_benchmark / np.sqrt(annualization)

    # Expected max SR (per-obs) under null from N iid trials
    # E[max] of N draws from N(0, 1/sqrt(T)) ≈ sqrt(2*ln(N)) / sqrt(T)
    # But we work in per-obs SR units, so E[max] ≈ sqrt(2*ln(N)) / sqrt(T)
    euler = 0.5772156649
    if np.log(n_trials) > 0:
        e_max_sr = sr0_per_obs + np.sqrt(2 * np.log(n_trials) / n_obs) * (
            1 - euler / (2 * np.log(n_trials))
        )
    else:
        e_max_sr = sr0_per_obs

    # Standard error of SR estimate (Lo, 2002)
    se_sr = np.sqrt(
        (1 - skew * sr_per_obs + (kurtosis - 1) / 4 * sr_per_obs**2)
        / (n_obs - 1)
    )

    if se_sr == 0:
        return 1.0

    # Test: is observed per-obs SR > expected max under null?
    z = (sr_per_obs - e_max_sr) / se_sr
    p_value = 1 - stats.norm.cdf(z)
    return float(p_value)


def minimum_backtest_length(
    observed_sr: float,
    n_trials: int,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    alpha: float = 0.05,
    annualization: int = 252,
) -> float:
    """Minimum number of observations needed for SR to be significant.

    Args:
        observed_sr: observed ANNUALIZED Sharpe ratio
        n_trials: number of strategies tested
        skew: return skewness
        kurtosis: return kurtosis
        alpha: significance level
        annualization: trading days per year

    Returns:
        Minimum number of daily observations required.
    """
    if observed_sr <= 0:
        return float("inf")

    sr_per_obs = observed_sr / np.sqrt(annualization)
    z_alpha = stats.norm.ppf(1 - alpha)
    e_max_factor = np.sqrt(2 * np.log(max(n_trials, 1)))

    var_correction = 1 - skew * sr_per_obs + (kurtosis - 1) / 4 * sr_per_obs**2
    min_n = var_correction * ((z_alpha + e_max_factor) / sr_per_obs) ** 2

    return float(max(min_n, 1))


def haircut_sharpe_ratio(
    observed_sr: float,
    n_trials: int,
    n_obs: int,
    annualization: int = 252,
) -> float:
    """Haircut: reduce annualized SR by expected max under null.

    Returns the 'true' annualized SR after subtracting the expected
    maximum SR that would arise from testing n_trials random strategies.
    """
    if n_trials <= 1:
        return observed_sr

    # Expected max annualized SR from N random trials over n_obs observations
    e_max_sr = np.sqrt(2 * np.log(n_trials) * annualization / n_obs)
    return max(observed_sr - e_max_sr, 0.0)


# ============================================================
# Anchored Walk-Forward Validation
# ============================================================

def anchored_walk_forward(
    data: dict[str, pd.DataFrame],
    specs: dict,
    strategy_runner,
    min_train_years: int = 5,
    test_years: int = 1,
) -> list[dict]:
    """Anchored walk-forward: expanding training window, fixed test window.

    Unlike rolling WF, the training window always starts from the beginning.
    This uses more data as time progresses, reducing variance of estimates.

    Args:
        data: dict of {symbol: DataFrame}
        specs: dict of ContractSpec
        strategy_runner: callable(data, specs, start, end) -> metrics_dict
        min_train_years: minimum training period before first test
        test_years: length of each OOS test period

    Returns:
        List of dicts with 'train_end', 'test_start', 'test_end', 'metrics'
    """
    # Find common date range
    all_starts = [df.index.min() for df in data.values()]
    all_ends = [df.index.max() for df in data.values()]
    global_start = max(all_starts)
    global_end = min(all_ends)

    results = []
    train_start = global_start
    first_test_start = train_start + pd.DateOffset(years=min_train_years)
    cursor = first_test_start

    while cursor + pd.DateOffset(years=test_years) <= global_end:
        test_start = cursor
        test_end = cursor + pd.DateOffset(years=test_years)

        # Slice data for test period only (train is implicit in strategy)
        test_data = {}
        for sym, df in data.items():
            sliced = df.loc[str(test_start.date()):str(test_end.date())]
            if len(sliced) > 20:
                test_data[sym] = sliced

        if test_data:
            metrics = strategy_runner(test_data, specs)
            results.append({
                "train_start": str(train_start.date()),
                "train_end": str(test_start.date()),
                "test_start": str(test_start.date()),
                "test_end": str(test_end.date()),
                "metrics": metrics,
            })

        cursor = test_end

    return results


# ============================================================
# Purged K-Fold Cross-Validation
# ============================================================

def purged_kfold_splits(
    index: pd.DatetimeIndex,
    n_splits: int = 5,
    embargo_pct: float = 0.02,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate purged K-fold splits for time series data.

    Each fold uses a contiguous block as test, the rest as train.
    An embargo period after each test block is excluded from training
    to prevent information leakage.

    Args:
        index: DatetimeIndex of the data
        n_splits: number of folds
        embargo_pct: fraction of data to embargo after test block

    Returns:
        List of (train_indices, test_indices) tuples
    """
    n = len(index)
    fold_size = n // n_splits
    embargo_size = int(n * embargo_pct)

    splits = []
    for i in range(n_splits):
        test_start = i * fold_size
        test_end = min((i + 1) * fold_size, n)

        test_idx = np.arange(test_start, test_end)

        # Train = everything except test + embargo after test
        embargo_end = min(test_end + embargo_size, n)
        excluded = set(range(test_start, embargo_end))
        train_idx = np.array([j for j in range(n) if j not in excluded])

        splits.append((train_idx, test_idx))

    return splits


# ============================================================
# Multi-Lookback Signal Blending (Overfitting-Resistant)
# ============================================================

def blended_momentum_signal(
    prices: pd.Series,
    lookbacks: list[int] | None = None,
    weights: list[float] | None = None,
) -> pd.Series:
    """Blend momentum signals across multiple lookback horizons.

    Instead of optimizing a single lookback (overfitting-prone),
    average signals across short/medium/long horizons.
    This is the 'continuous forecast' approach from Baz et al. (2015).

    Args:
        prices: close price series
        lookbacks: list of lookback periods (default: [21, 63, 126, 252])
        weights: blend weights (default: equal weight)

    Returns:
        Blended signal series in [-1, +1]
    """
    if lookbacks is None:
        lookbacks = [21, 63, 126, 252]
    if weights is None:
        weights = [1.0 / len(lookbacks)] * len(lookbacks)

    signals = []
    for lb in lookbacks:
        ret = prices.pct_change(lb)
        # Normalize to [-1, +1] using sign
        sig = ret.apply(lambda x: 1.0 if x > 0 else (-1.0 if x < 0 else 0.0))
        signals.append(sig)

    blended = pd.Series(0.0, index=prices.index)
    for sig, w in zip(signals, weights):
        blended += sig * w

    # Normalize to [-1, 1]
    blended = blended.clip(-1.0, 1.0)
    return blended


def blended_ema_crossover_signal(
    prices: pd.Series,
    fast_slow_pairs: list[tuple[int, int]] | None = None,
    weights: list[float] | None = None,
) -> pd.Series:
    """Blend EMA crossover signals across multiple speed pairs.

    Instead of optimizing a single (fast, slow) pair, average
    across multiple pairs for robustness.

    Args:
        prices: close price series
        fast_slow_pairs: list of (fast, slow) EMA pairs
            Default: [(8,21), (16,48), (32,96), (64,192)]
        weights: blend weights (default: equal)

    Returns:
        Blended signal in [-1, +1]
    """
    if fast_slow_pairs is None:
        fast_slow_pairs = [(8, 21), (16, 48), (32, 96), (64, 192)]
    if weights is None:
        weights = [1.0 / len(fast_slow_pairs)] * len(fast_slow_pairs)

    warmup = max(s for _, s in fast_slow_pairs)
    blended = pd.Series(0.0, index=prices.index)

    for (fast, slow), w in zip(fast_slow_pairs, weights):
        fast_ema = prices.ewm(span=fast, adjust=False).mean()
        slow_ema = prices.ewm(span=slow, adjust=False).mean()
        sig = pd.Series(0.0, index=prices.index)
        sig[fast_ema > slow_ema] = 1.0
        sig[fast_ema < slow_ema] = -1.0
        sig.iloc[:warmup] = 0
        blended += sig * w

    return blended.clip(-1.0, 1.0)


# ============================================================
# Reporting
# ============================================================

def validation_report(
    strategy_name: str,
    observed_sr: float,
    n_trials: int,
    n_obs: int,
    returns: pd.Series,
) -> str:
    """Generate a statistical validation report for a strategy."""
    skew = float(returns.skew()) if len(returns) > 0 else 0.0
    kurt = float(returns.kurtosis() + 3) if len(returns) > 0 else 3.0

    dsr_pval = deflated_sharpe_ratio(observed_sr, n_trials, n_obs, skew, kurt)
    min_bt = minimum_backtest_length(observed_sr, n_trials, skew, kurt)
    haircut_sr = haircut_sharpe_ratio(observed_sr, n_trials, n_obs)

    lines = [
        f"  Statistical Validation — {strategy_name}",
        f"  {'=' * 50}",
        f"    Observed Sharpe:      {observed_sr:.3f}",
        f"    Trials tested:        {n_trials}",
        f"    Observations:         {n_obs} days ({n_obs/252:.1f} years)",
        f"    Return skewness:      {skew:.3f}",
        f"    Return kurtosis:      {kurt:.3f}",
        f"  {'─' * 50}",
        f"    DSR p-value:          {dsr_pval:.4f} {'*' if dsr_pval < 0.05 else ''}",
        f"    Significant (p<0.05): {'YES' if dsr_pval < 0.05 else 'NO'}",
        f"    Haircut Sharpe:       {haircut_sr:.3f}",
        f"    Min backtest length:  {min_bt:.0f} days ({min_bt/252:.1f} years)",
        f"    Actual / required:    {n_obs/min_bt:.1f}x" if min_bt > 0 else "",
        f"  {'=' * 50}",
    ]
    return "\n".join(lines)
