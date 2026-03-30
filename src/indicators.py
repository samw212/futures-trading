"""Indicator registry — type-safe factor access without string-name coupling.

Wraps FactorPipeline to let strategies look up computed values by
Factor *instance* rather than by reconstructing column name strings.

    zscore = ZScore(period=20)

    # Old way (fragile):
    val = factors[f"zscore_{self.params.get('zscore_period', 20)}"]

    # New way (type-safe):
    val = registry.get(zscore)
"""

from __future__ import annotations

import pandas as pd

from .factors import Factor, FactorPipeline


class IndicatorRegistry:
    """Pre-computed indicator values with type-safe access."""

    def __init__(self, df: pd.DataFrame, factors: list[Factor]):
        self._pipeline = FactorPipeline(factors)
        self._df = self._pipeline.compute_all(df)
        self._factors = {id(f): f for f in factors}
        self._name_map = {id(f): f.name for f in factors}

    # ------------------------------------------------------------------
    # Access by Factor instance (preferred)
    # ------------------------------------------------------------------

    def get(self, factor: Factor, idx: int | None = None) -> float | pd.Series:
        """Look up a factor's value by its instance.

        Args:
            factor: The same Factor object declared in ``indicators()``.
            idx: If provided, return the scalar at this *positional* index.
                 If ``None``, return the full Series.

        Returns:
            Scalar float when *idx* is given, otherwise ``pd.Series``.
        """
        col = self._resolve(factor)
        if idx is not None:
            return self._df[col].iloc[idx]
        return self._df[col]

    def get_at(self, factor: Factor, timestamp: pd.Timestamp) -> float:
        """Look up a factor value at a specific timestamp (label-based)."""
        col = self._resolve(factor)
        return self._df[col].at[timestamp]

    # ------------------------------------------------------------------
    # Bulk access
    # ------------------------------------------------------------------

    @property
    def df(self) -> pd.DataFrame:
        """Full DataFrame with OHLCV + all factor columns."""
        return self._df

    @property
    def timestamps(self) -> list[pd.Timestamp]:
        return self._df.index.tolist()

    def bar(self, idx: int) -> pd.Series:
        """Return the full row (OHLCV + factors) at positional index *idx*."""
        return self._df.iloc[idx]

    def __len__(self) -> int:
        return len(self._df)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _resolve(self, factor: Factor) -> str:
        """Resolve a Factor instance to its column name."""
        # Fast path: exact same object
        fid = id(factor)
        if fid in self._name_map:
            return self._name_map[fid]

        # Slow path: match by name (for factors reconstructed across calls)
        name = factor.name
        if name in self._df.columns:
            # Cache for future lookups
            self._name_map[fid] = name
            self._factors[fid] = factor
            return name

        raise KeyError(
            f"Factor '{name}' not found in registry.  "
            f"Available: {[f.name for f in self._factors.values()]}"
        )
