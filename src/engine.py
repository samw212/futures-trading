"""Backtest engine — bar-by-bar event-driven simulation.

Pipeline per bar:
  1. Mark-to-market portfolio at bar close.
  2. Fill pending orders against current bar.
  3. alpha.on_bar()  → TargetPosition (direction + conviction).
  4. Convert target into orders (market order for the position delta).
  5. Queue orders for next-bar fill (prevents lookahead bias).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from uuid import uuid4

import pandas as pd

from .contracts import ContractSpec, get_spec
from .data_loader import load_data
from .indicators import IndicatorBook
from .strategy import AlphaModel, TargetPosition


# ======================================================================
# Orders & Fills
# ======================================================================

class OrderSide(Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(Enum):
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"


@dataclass
class Order:
    timestamp: pd.Timestamp
    symbol: str
    side: OrderSide
    order_type: OrderType
    quantity: int
    price: float | None = None        # for LIMIT
    stop_price: float | None = None   # for STOP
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


# ======================================================================
# Fill simulator
# ======================================================================

class FillSimulator:
    """Simulate order execution against a single OHLCV bar."""

    def __init__(self, spec: ContractSpec):
        self.spec = spec

    def try_fill(self, order: Order, bar: pd.Series, ts: pd.Timestamp) -> Fill | None:
        if order.order_type == OrderType.MARKET:
            return self._fill_market(order, bar, ts)
        if order.order_type == OrderType.LIMIT:
            return self._fill_limit(order, bar, ts)
        if order.order_type == OrderType.STOP:
            return self._fill_stop(order, bar, ts)
        return None

    def _fill_market(self, order: Order, bar: pd.Series, ts: pd.Timestamp) -> Fill:
        slip_dir = 1 if order.side == OrderSide.BUY else -1
        slippage = self.spec.slippage_ticks * self.spec.tick_size * slip_dir
        fill_price = self.spec.round_to_tick(bar["open"] + slippage)
        commission = self.spec.commission_per_side * order.quantity
        return Fill(
            order_id=order.order_id, timestamp=ts, symbol=order.symbol,
            side=order.side, quantity=order.quantity,
            fill_price=fill_price, commission=commission,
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
            order_id=order.order_id, timestamp=ts, symbol=order.symbol,
            side=order.side, quantity=order.quantity,
            fill_price=fill_price, commission=commission, slippage=0.0,
        )

    def _fill_stop(self, order: Order, bar: pd.Series, ts: pd.Timestamp) -> Fill | None:
        if order.stop_price is None:
            return None
        if order.side == OrderSide.BUY and bar["high"] >= order.stop_price:
            triggered = max(order.stop_price, bar["open"])
        elif order.side == OrderSide.SELL and bar["low"] <= order.stop_price:
            triggered = min(order.stop_price, bar["open"])
        else:
            return None
        slip_dir = 1 if order.side == OrderSide.BUY else -1
        slippage = self.spec.slippage_ticks * self.spec.tick_size * slip_dir
        fill_price = self.spec.round_to_tick(triggered + slippage)
        commission = self.spec.commission_per_side * order.quantity
        return Fill(
            order_id=order.order_id, timestamp=ts, symbol=order.symbol,
            side=order.side, quantity=order.quantity,
            fill_price=fill_price, commission=commission,
            slippage=abs(slippage) * order.quantity,
        )


# ======================================================================
# Portfolio — position tracking, PnL, trade records
# ======================================================================

@dataclass
class TradeRecord:
    symbol: str
    side: str           # "long" or "short"
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    quantity: int
    pnl: float
    commission: float
    bars_held: int


class Portfolio:
    """Cash + single position + equity curve + completed trade records."""

    def __init__(self, initial_capital: float, spec: ContractSpec):
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.spec = spec
        # Current position (None = flat)
        self._position_qty: int = 0
        self._entry_price: float = 0.0
        self._entry_time: pd.Timestamp | None = None
        self._bar_at_entry: int = 0
        self._bar_count: int = 0
        # History
        self.trades: list[TradeRecord] = []
        self.equity_history: list[tuple[pd.Timestamp, float]] = []
        self._last_price: float = 0.0

    @property
    def position(self) -> int:
        return self._position_qty

    @property
    def equity(self) -> float:
        return self.cash + self._unrealised_pnl

    @property
    def _unrealised_pnl(self) -> float:
        if self._position_qty == 0:
            return 0.0
        return self.spec.pnl(self._entry_price, self._last_price, self._position_qty)

    def mark(self, ts: pd.Timestamp, price: float) -> None:
        """Mark-to-market at current bar close."""
        self._last_price = price
        self._bar_count += 1
        self.equity_history.append((ts, self.equity))

    def apply_fill(self, fill: Fill) -> TradeRecord | None:
        """Apply a fill. Returns a TradeRecord if a position was closed."""
        self.cash -= fill.commission
        fill_qty = fill.quantity if fill.side == OrderSide.BUY else -fill.quantity
        old_qty = self._position_qty
        new_qty = old_qty + fill_qty

        if old_qty == 0:
            # Open new position
            self._position_qty = new_qty
            self._entry_price = fill.fill_price
            self._entry_time = fill.timestamp
            self._bar_at_entry = self._bar_count
            return None

        if new_qty == 0:
            # Full close
            pnl = self.spec.pnl(self._entry_price, fill.fill_price, old_qty)
            self.cash += pnl
            trade = TradeRecord(
                symbol=fill.symbol,
                side="long" if old_qty > 0 else "short",
                entry_time=self._entry_time,
                exit_time=fill.timestamp,
                entry_price=self._entry_price,
                exit_price=fill.fill_price,
                quantity=abs(old_qty),
                pnl=pnl - fill.commission,
                commission=fill.commission,
                bars_held=self._bar_count - self._bar_at_entry,
            )
            self.trades.append(trade)
            self._position_qty = 0
            self._entry_price = 0.0
            self._entry_time = None
            return trade

        if (old_qty > 0 and new_qty < 0) or (old_qty < 0 and new_qty > 0):
            # Flip — close old, open new
            close_pnl = self.spec.pnl(self._entry_price, fill.fill_price, old_qty)
            self.cash += close_pnl
            trade = TradeRecord(
                symbol=fill.symbol,
                side="long" if old_qty > 0 else "short",
                entry_time=self._entry_time,
                exit_time=fill.timestamp,
                entry_price=self._entry_price,
                exit_price=fill.fill_price,
                quantity=abs(old_qty),
                pnl=close_pnl - fill.commission,
                commission=fill.commission,
                bars_held=self._bar_count - self._bar_at_entry,
            )
            self.trades.append(trade)
            self._position_qty = new_qty
            self._entry_price = fill.fill_price
            self._entry_time = fill.timestamp
            self._bar_at_entry = self._bar_count
            return trade

        # Adding to or partially closing — update quantity, keep entry price
        self._position_qty = new_qty
        return None


# ======================================================================
# Backtest config & result
# ======================================================================

@dataclass
class BacktestConfig:
    symbol: str
    start_date: str
    end_date: str
    interval: str = "5m"
    initial_capital: float = 100_000.0
    data_source: str = "yahoo"
    data_path: str | None = None
    fill_on_next_bar: bool = True


@dataclass
class BacktestResult:
    config: BacktestConfig
    equity_curve: pd.Series
    trades: list[TradeRecord]
    orders: list[Order]
    fills: list[Fill]
    metrics: dict = field(default_factory=dict)
    factors_df: pd.DataFrame = field(default_factory=pd.DataFrame)


# ======================================================================
# Engine
# ======================================================================

def _target_to_orders(
    target: TargetPosition,
    current_position: int,
    ts: pd.Timestamp,
) -> list[Order]:
    """Convert a TargetPosition into market orders for the delta."""
    # Target quantity: direction * 1 contract (strength ignored at this level)
    target_qty = target.direction  # +1, -1, or 0
    delta = target_qty - current_position
    if delta == 0:
        return []
    side = OrderSide.BUY if delta > 0 else OrderSide.SELL
    return [Order(
        timestamp=ts,
        symbol=target.symbol,
        side=side,
        order_type=OrderType.MARKET,
        quantity=abs(delta),
    )]


class Engine:
    """Bar-by-bar backtester.

    Pipeline per bar:
      1. portfolio.mark(close)
      2. fill pending orders against current bar
      3. alpha.on_bar() → TargetPosition
      4. convert to orders
      5. queue for next-bar fill
    """

    def __init__(self, config: BacktestConfig, alpha: AlphaModel):
        self.config = config
        self.alpha = alpha

    def run(self) -> BacktestResult:
        # --- Load data ---
        loader_kwargs = {}
        if self.config.data_path:
            loader_kwargs["data_dir"] = self.config.data_path

        df = load_data(
            symbol=self.config.symbol,
            start=self.config.start_date,
            end=self.config.end_date,
            source=self.config.data_source,
            interval=self.config.interval,
            **loader_kwargs,
        )
        if df.empty:
            raise ValueError("No data loaded. Check symbol, dates, and data source.")

        # --- Setup ---
        spec = get_spec(self.config.symbol)
        portfolio = Portfolio(self.config.initial_capital, spec)
        fill_sim = FillSimulator(spec)

        # --- Pre-compute indicators ---
        book = IndicatorBook(df, self.alpha.indicators())

        # --- Bar loop ---
        all_orders: list[Order] = []
        all_fills: list[Fill] = []
        pending: list[Order] = []

        for i in range(len(book)):
            ts = book.timestamps[i]
            bar = book.bar(i)

            # 1. Mark-to-market
            portfolio.mark(ts, bar["close"])

            # 2. Fill pending orders
            still_pending: list[Order] = []
            for order in pending:
                fill = fill_sim.try_fill(order, bar, ts)
                if fill is not None:
                    portfolio.apply_fill(fill)
                    all_fills.append(fill)
                else:
                    # Expire DAY orders at date boundary
                    if order.time_in_force == "DAY":
                        if hasattr(order.timestamp, "date") and hasattr(ts, "date"):
                            if order.timestamp.date() != ts.date():
                                continue
                    still_pending.append(order)
            pending = still_pending

            # 3. Alpha → target
            target = self.alpha.on_bar(ts, bar, book, i, portfolio.position)

            # 4. Target → orders
            new_orders = _target_to_orders(target, portfolio.position, ts)

            # 5. Queue or fill immediately
            if new_orders:
                all_orders.extend(new_orders)
                if self.config.fill_on_next_bar:
                    pending.extend(new_orders)
                else:
                    for order in new_orders:
                        fill = fill_sim.try_fill(order, bar, ts)
                        if fill is not None:
                            portfolio.apply_fill(fill)
                            all_fills.append(fill)
                        else:
                            pending.append(order)

        # --- Build result ---
        eq_data = portfolio.equity_history
        equity_curve = pd.Series(
            [e for _, e in eq_data],
            index=pd.DatetimeIndex([t for t, _ in eq_data]),
            name="equity",
        )

        result = BacktestResult(
            config=self.config,
            equity_curve=equity_curve,
            trades=portfolio.trades,
            orders=all_orders,
            fills=all_fills,
            factors_df=book.df,
        )

        from .evaluation import Evaluator
        result.metrics = Evaluator.compute_metrics(result)
        return result
