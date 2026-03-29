from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .contracts import ContractSpec
from .orders import Fill, OrderSide


@dataclass
class Position:
    symbol: str
    quantity: int  # positive=long, negative=short
    avg_entry_price: float
    entry_time: pd.Timestamp

    @property
    def is_long(self) -> bool:
        return self.quantity > 0

    @property
    def is_short(self) -> bool:
        return self.quantity < 0


@dataclass
class TradeRecord:
    symbol: str
    side: str  # "long" or "short"
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    quantity: int
    pnl: float
    commission: float
    bars_held: int


class Portfolio:
    """Tracks cash, positions, margin, and trade history."""

    def __init__(self, initial_capital: float, spec: ContractSpec):
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.spec = spec
        self.position: Position | None = None
        self.trades: list[TradeRecord] = []
        self.equity_curve: list[tuple[pd.Timestamp, float]] = []
        self._bar_count_at_entry: int = 0
        self._current_bar_count: int = 0

    @property
    def current_position(self) -> int:
        if self.position is None:
            return 0
        return self.position.quantity

    @property
    def equity(self) -> float:
        return self.cash + self._unrealized_pnl

    @property
    def _unrealized_pnl(self) -> float:
        if self.position is None or not hasattr(self, "_last_price"):
            return 0.0
        return self.spec.pnl(
            self.position.avg_entry_price,
            self._last_price,
            self.position.quantity,
        )

    def update_mark(self, timestamp: pd.Timestamp, price: float) -> None:
        self._last_price = price
        self._current_bar_count += 1
        self.equity_curve.append((timestamp, self.equity))

    def apply_fill(self, fill: Fill) -> TradeRecord | None:
        self.cash -= fill.commission
        fill_qty = fill.quantity if fill.side == OrderSide.BUY else -fill.quantity
        trade_record = None

        if self.position is None:
            # New position
            self.position = Position(
                symbol=fill.symbol,
                quantity=fill_qty,
                avg_entry_price=fill.fill_price,
                entry_time=fill.timestamp,
            )
            self._bar_count_at_entry = self._current_bar_count
        else:
            old_qty = self.position.quantity
            new_qty = old_qty + fill_qty

            if new_qty == 0:
                # Full close
                pnl = self.spec.pnl(
                    self.position.avg_entry_price,
                    fill.fill_price,
                    old_qty,
                )
                self.cash += pnl
                trade_record = TradeRecord(
                    symbol=fill.symbol,
                    side="long" if old_qty > 0 else "short",
                    entry_time=self.position.entry_time,
                    exit_time=fill.timestamp,
                    entry_price=self.position.avg_entry_price,
                    exit_price=fill.fill_price,
                    quantity=abs(old_qty),
                    pnl=pnl - fill.commission,  # net of close commission
                    commission=fill.commission,
                    bars_held=self._current_bar_count - self._bar_count_at_entry,
                )
                self.position = None
            elif (old_qty > 0 and new_qty < 0) or (old_qty < 0 and new_qty > 0):
                # Flip: close existing, open opposite
                close_pnl = self.spec.pnl(
                    self.position.avg_entry_price,
                    fill.fill_price,
                    old_qty,
                )
                self.cash += close_pnl
                trade_record = TradeRecord(
                    symbol=fill.symbol,
                    side="long" if old_qty > 0 else "short",
                    entry_time=self.position.entry_time,
                    exit_time=fill.timestamp,
                    entry_price=self.position.avg_entry_price,
                    exit_price=fill.fill_price,
                    quantity=abs(old_qty),
                    pnl=close_pnl - fill.commission,
                    commission=fill.commission,
                    bars_held=self._current_bar_count - self._bar_count_at_entry,
                )
                self.position = Position(
                    symbol=fill.symbol,
                    quantity=new_qty,
                    avg_entry_price=fill.fill_price,
                    entry_time=fill.timestamp,
                )
                self._bar_count_at_entry = self._current_bar_count
            elif abs(new_qty) > abs(old_qty):
                # Adding to position — average the entry
                total_cost = (
                    self.position.avg_entry_price * abs(old_qty)
                    + fill.fill_price * fill.quantity
                )
                self.position = Position(
                    symbol=self.position.symbol,
                    quantity=new_qty,
                    avg_entry_price=total_cost / abs(new_qty),
                    entry_time=self.position.entry_time,
                )
            else:
                # Partial close
                closed_qty = abs(fill_qty)
                pnl = self.spec.pnl(
                    self.position.avg_entry_price,
                    fill.fill_price,
                    -fill_qty if old_qty > 0 else fill_qty,
                )
                # Fix: pnl for partial close
                pnl = self.spec.pnl(
                    self.position.avg_entry_price,
                    fill.fill_price,
                    old_qty / abs(old_qty) * closed_qty,
                )
                self.cash += pnl
                trade_record = TradeRecord(
                    symbol=fill.symbol,
                    side="long" if old_qty > 0 else "short",
                    entry_time=self.position.entry_time,
                    exit_time=fill.timestamp,
                    entry_price=self.position.avg_entry_price,
                    exit_price=fill.fill_price,
                    quantity=closed_qty,
                    pnl=pnl - fill.commission,
                    commission=fill.commission,
                    bars_held=self._current_bar_count - self._bar_count_at_entry,
                )
                self.position = Position(
                    symbol=self.position.symbol,
                    quantity=new_qty,
                    avg_entry_price=self.position.avg_entry_price,
                    entry_time=self.position.entry_time,
                )

        if trade_record is not None:
            self.trades.append(trade_record)
        return trade_record

    def check_margin(self) -> bool:
        if self.position is None:
            return True
        required = self.spec.margin_required(self.position.quantity)
        return self.equity >= required
