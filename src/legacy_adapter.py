"""Backward-compatibility adapter — wraps old Strategy subclasses as AlphaModels.

Allows existing strategies (which return ``list[Order]`` from ``on_bar``)
to run on the new Engine without modification.

Usage:
    from src.legacy_adapter import LegacyAlphaAdapter

    old_strategy = MeanReversionES(symbol="ES", spec=spec, params={})
    alpha = LegacyAlphaAdapter(old_strategy)
    result = Engine(config, alpha).run()
"""

from __future__ import annotations

import pandas as pd

from .alpha import AlphaModel, TargetPosition
from .factors import Factor
from .indicators import IndicatorRegistry
from .orders import OrderSide
from .strategy import Strategy


class LegacyAlphaAdapter(AlphaModel):
    """Wraps an old-style ``Strategy`` into the new ``AlphaModel`` interface.

    The adapter calls ``strategy.on_bar()`` (which returns orders), then
    extracts the directional intent from the first order to produce a
    ``TargetPosition``.  When used with the new ``Engine``, the adapter's
    TargetPosition flows through the RiskModel and ExecutionModel pipeline.

    .. note::

       Because the old strategy already produces fully-formed orders,
       you typically want to pair this adapter with ``NullRiskModel``
       and ``MarketOrderExecution`` to preserve the original behavior.
       Alternatively, use ``LegacyEngine`` directly for zero overhead.
    """

    def __init__(self, strategy: Strategy):
        self._strategy = strategy
        super().__init__(strategy.symbol, strategy.spec, strategy.params)

    @property
    def name(self) -> str:
        return self._strategy.name

    def indicators(self) -> list[Factor]:
        return self._strategy.get_factors()

    def on_bar(
        self,
        timestamp: pd.Timestamp,
        bar: pd.Series,
        indicators: IndicatorRegistry,
        current_position: int,
    ) -> TargetPosition:
        # Inject portfolio into old strategy (it expects self.portfolio)
        # We need a minimal Portfolio-like object for position queries.
        # The real Portfolio is managed by the Engine, so we create a shim.
        from .portfolio import Portfolio
        if self._strategy.portfolio is None:
            self._strategy.portfolio = Portfolio(0, self._strategy.spec)
        # Sync position state
        self._strategy.portfolio._last_price = bar["close"]

        # Old strategy reads self.portfolio.current_position, which we
        # cannot easily sync without the real Portfolio. Instead we
        # use a lightweight shim.
        shim = _PositionShim(current_position, bar["close"])
        self._strategy.portfolio = shim  # type: ignore[assignment]

        orders = self._strategy.on_bar(timestamp, bar, bar)
        if not orders:
            return TargetPosition(self.symbol, 0, 0.0)

        # Extract direction from the first order
        order = orders[0]
        direction = 1 if order.side == OrderSide.BUY else -1
        return TargetPosition(self.symbol, direction, 1.0)


class _PositionShim:
    """Minimal stand-in for Portfolio so old strategies can read current_position."""

    def __init__(self, position: int, last_price: float):
        self._position = position
        self._last_price = last_price

    @property
    def current_position(self) -> int:
        return self._position

    @property
    def equity(self) -> float:
        return 0.0  # not used by alpha logic
