from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from uuid import uuid4

import pandas as pd

from .contracts import ContractSpec


class OrderType(Enum):
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"


class OrderSide(Enum):
    BUY = "buy"
    SELL = "sell"


@dataclass
class Order:
    timestamp: pd.Timestamp
    symbol: str
    side: OrderSide
    order_type: OrderType
    quantity: int
    price: float | None = None  # limit price
    stop_price: float | None = None
    time_in_force: str = "DAY"
    order_id: str = field(default_factory=lambda: str(uuid4())[:8])


@dataclass
class Fill:
    order_id: str
    timestamp: pd.Timestamp
    symbol: str
    side: OrderSide
    quantity: int
    fill_price: float
    commission: float
    slippage: float


class FillSimulator:
    """Simulates order fills against bar data."""

    def __init__(self, spec: ContractSpec):
        self.spec = spec

    def try_fill(self, order: Order, bar: pd.Series, bar_timestamp: pd.Timestamp) -> Fill | None:
        """Attempt to fill an order against the current bar.

        Market orders: fill at bar open + slippage.
        Limit orders: fill if price reached within bar.
        Stop orders: fill if stop price triggered within bar.
        Returns None if not filled.
        """
        if order.order_type == OrderType.MARKET:
            return self._fill_market(order, bar, bar_timestamp)
        elif order.order_type == OrderType.LIMIT:
            return self._fill_limit(order, bar, bar_timestamp)
        elif order.order_type == OrderType.STOP:
            return self._fill_stop(order, bar, bar_timestamp)
        return None

    def _fill_market(self, order: Order, bar: pd.Series, ts: pd.Timestamp) -> Fill:
        slip_dir = 1 if order.side == OrderSide.BUY else -1
        slippage = self.spec.slippage_ticks * self.spec.tick_size * slip_dir
        fill_price = self.spec.round_to_tick(bar["open"] + slippage)
        commission = self.spec.commission_per_side * order.quantity
        return Fill(
            order_id=order.order_id,
            timestamp=ts,
            symbol=order.symbol,
            side=order.side,
            quantity=order.quantity,
            fill_price=fill_price,
            commission=commission,
            slippage=abs(slippage) * order.quantity,
        )

    def _fill_limit(self, order: Order, bar: pd.Series, ts: pd.Timestamp) -> Fill | None:
        if order.price is None:
            return None
        if order.side == OrderSide.BUY and bar["low"] <= order.price:
            fill_price = min(order.price, bar["open"])
        elif order.side == OrderSide.SELL and bar["high"] >= order.price:
            fill_price = max(order.price, bar["open"])
        else:
            return None

        fill_price = self.spec.round_to_tick(fill_price)
        commission = self.spec.commission_per_side * order.quantity
        return Fill(
            order_id=order.order_id,
            timestamp=ts,
            symbol=order.symbol,
            side=order.side,
            quantity=order.quantity,
            fill_price=fill_price,
            commission=commission,
            slippage=0.0,
        )

    def _fill_stop(self, order: Order, bar: pd.Series, ts: pd.Timestamp) -> Fill | None:
        if order.stop_price is None:
            return None
        # Stop buy triggers when price rises to stop level
        if order.side == OrderSide.BUY and bar["high"] >= order.stop_price:
            triggered_price = max(order.stop_price, bar["open"])
        elif order.side == OrderSide.SELL and bar["low"] <= order.stop_price:
            triggered_price = min(order.stop_price, bar["open"])
        else:
            return None

        # Once triggered, fill with slippage
        slip_dir = 1 if order.side == OrderSide.BUY else -1
        slippage = self.spec.slippage_ticks * self.spec.tick_size * slip_dir
        fill_price = self.spec.round_to_tick(triggered_price + slippage)
        commission = self.spec.commission_per_side * order.quantity
        return Fill(
            order_id=order.order_id,
            timestamp=ts,
            symbol=order.symbol,
            side=order.side,
            quantity=order.quantity,
            fill_price=fill_price,
            commission=commission,
            slippage=abs(slippage) * order.quantity,
        )
