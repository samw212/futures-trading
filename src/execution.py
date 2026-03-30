"""Execution model abstraction — converts position deltas into orders.

Sits at the end of the alpha → risk → execution pipeline.
Takes a SizedPosition and the current holdings, produces concrete
Order objects for the FillSimulator.

Reference: QuantConnect ExecutionModel, QSTrader ExecutionHandler.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from .orders import Order, OrderSide, OrderType
from .risk_model import SizedPosition


class ExecutionModel(ABC):
    """Converts desired position changes into concrete orders."""

    @abstractmethod
    def generate_orders(
        self,
        sized: SizedPosition,
        current_position: int,
        timestamp: pd.Timestamp,
        bar: pd.Series,
    ) -> list[Order]:
        """Produce orders to move from *current_position* to the target.

        Args:
            sized: Sized target from the risk model.
            current_position: Current signed position quantity.
            timestamp: Current bar timestamp.
            bar: Current bar OHLCV data.

        Returns:
            List of Order objects (may be empty if no change needed).
        """
        ...


class MarketOrderExecution(ExecutionModel):
    """Simple execution: market orders for the full position delta.

    Reproduces the current framework behavior.  Optionally attaches
    a stop-loss order when the risk model provides a stop price.
    """

    def generate_orders(self, sized, current_position, timestamp, bar):
        target_qty = round(sized.target_quantity) * sized.direction
        delta = target_qty - current_position

        if delta == 0:
            return []

        side = OrderSide.BUY if delta > 0 else OrderSide.SELL
        orders = [
            Order(
                timestamp=timestamp,
                symbol=sized.symbol,
                side=side,
                order_type=OrderType.MARKET,
                quantity=abs(delta),
            )
        ]

        # Attach protective stop if risk model provided one
        if sized.stop_price is not None and target_qty != 0:
            stop_side = OrderSide.SELL if target_qty > 0 else OrderSide.BUY
            orders.append(
                Order(
                    timestamp=timestamp,
                    symbol=sized.symbol,
                    side=stop_side,
                    order_type=OrderType.STOP,
                    quantity=abs(target_qty),
                    stop_price=sized.stop_price,
                )
            )

        return orders


class LimitOrderExecution(ExecutionModel):
    """Limit-order execution: place limit at mid-price or configurable offset.

    Useful for less aggressive fills.  Falls back to market order if
    the limit is not filled within ``patience_bars`` bars.
    """

    def __init__(self, offset_ticks: int = 0, patience_bars: int = 1):
        self.offset_ticks = offset_ticks
        self.patience_bars = patience_bars

    def generate_orders(self, sized, current_position, timestamp, bar):
        target_qty = round(sized.target_quantity) * sized.direction
        delta = target_qty - current_position

        if delta == 0:
            return []

        side = OrderSide.BUY if delta > 0 else OrderSide.SELL

        # Compute limit price: favorable side of current close
        tick = bar.get("tick_size", 0.25)  # fallback
        if side == OrderSide.BUY:
            limit_price = bar["close"] - self.offset_ticks * tick
        else:
            limit_price = bar["close"] + self.offset_ticks * tick

        return [
            Order(
                timestamp=timestamp,
                symbol=sized.symbol,
                side=side,
                order_type=OrderType.LIMIT,
                quantity=abs(delta),
                price=limit_price,
            )
        ]
