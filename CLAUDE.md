# Futures Backtesting Framework

Minimal event-driven intraday futures backtesting system. Four parts: **Data**, **Strategy**, **Engine**, **Evaluation**.

## Quick Start

```bash
pip install pandas numpy matplotlib scipy pyyaml pyarrow yfinance

python run_backtest.py
python run_backtest.py --symbol NQ --interval 1m --start 2026-03-15 --end 2026-03-22
python run_backtest.py --source csv --data-path data/raw
python run_backtest.py --no-plot --save-plot results.png
```

## Architecture

```
config/futures_specs.yaml       Contract specs (multiplier, tick, margin, commission)
src/
  contracts.py                  ContractSpec dataclass + YAML loader
  data_loader.py                Yahoo, CSV, Parquet loaders → normalized OHLCV DataFrame
  indicators.py                 Indicator ABC + builtins + IndicatorBook (typed access)
  strategy.py                   AlphaModel ABC + TargetPosition dataclass
  engine.py                     Order/Fill/FillSimulator, Portfolio, Engine bar loop
  evaluation.py                 Metrics + summary report + 4-panel plot
strategies/
  mean_reversion_es.py          Sample: VWAP z-score mean reversion on ES
run_backtest.py                 CLI entry point
```

### Data Flow

```
Data Source (Yahoo/CSV/Parquet)
  → Normalized OHLCV DataFrame (UTC DatetimeIndex)
    → IndicatorBook pre-computes all indicator columns
      → Engine bar loop:
          1. Mark-to-market portfolio at bar close
          2. Fill pending orders against current bar
          3. alpha.on_bar() → TargetPosition (direction + strength)
          4. Convert target delta into market orders
          5. Queue orders (fill_on_next_bar prevents lookahead)
        → BacktestResult (equity curve, trades, fills, metrics)
          → Evaluator (report + plots)
```

### Fill Model

- `fill_on_next_bar=True` (default): orders from bar N fill on bar N+1 open. Prevents lookahead bias.
- Market orders: fill at bar open ± `slippage_ticks × tick_size` (adverse direction).
- Limit orders: fill if bar low ≤ limit (buy) or bar high ≥ limit (sell). Fill price = min(limit, open) for buys.
- Stop orders: trigger if bar high ≥ stop (buy) or bar low ≤ stop (sell). Then fill with slippage.
- DAY orders expire at end of trading date.

## Writing a New Strategy

Subclass `AlphaModel`, implement three things:

```python
from src.strategy import AlphaModel, TargetPosition
from src.indicators import RSI, ATR, Indicator

class MyStrategy(AlphaModel):

    def __init__(self, symbol, spec, params=None):
        super().__init__(symbol, spec, params)
        self.rsi = RSI(period=14)
        self.atr = ATR(period=14)

    @property
    def name(self) -> str:
        return "my_strategy"

    def indicators(self) -> list[Indicator]:
        return [self.rsi, self.atr]

    def on_bar(self, timestamp, bar, book, bar_idx, position):
        rsi = book.get(self.rsi, bar_idx)    # typed access, no string lookup
        if position == 0 and rsi < 30:
            return TargetPosition(self.symbol, 1)   # go long
        if position > 0 and rsi > 70:
            return TargetPosition(self.symbol, 0)   # go flat
        return TargetPosition(self.symbol, 1 if position > 0 else 0)
```

Then run it:

```python
from src.contracts import get_spec
from src.engine import BacktestConfig, Engine
from src.evaluation import Evaluator

config = BacktestConfig(symbol="ES", start_date="2026-03-10", end_date="2026-03-22", interval="5m")
spec = get_spec("ES")
strategy = MyStrategy(symbol="ES", spec=spec, params={})
result = Engine(config, strategy).run()
print(Evaluator.summary_report(result))
Evaluator.plot_results(result)
```

## Key Design Decisions

1. **Strategies return TargetPosition, not Orders.** The alpha model says "I want to be long" (direction + conviction). The engine converts position deltas into orders. This separates *what to trade* from *how to execute*.

2. **Indicators accessed by instance, not string name.** Strategies hold `self.rsi = RSI(14)` and call `book.get(self.rsi, bar_idx)`. No fragile `f"rsi_{period}"` string coupling.

3. **One engine, one file for fills + portfolio.** Orders, fills, portfolio tracking, and the bar loop all live in `engine.py`. No circular dependencies between scattered modules.

4. **No dead abstractions.** No unused Signal generators, no empty base classes, no parallel vectorized code path. Everything in the codebase is wired end-to-end.

## Available Indicators

| Class | Name Pattern | Parameters | Description |
|-------|-------------|------------|-------------|
| `SMA` | `sma_{period}` | `period=20, column="close"` | Simple moving average |
| `EMA` | `ema_{period}` | `period=20, column="close"` | Exponential moving average |
| `RSI` | `rsi_{period}` | `period=14` | Relative strength index (0-100) |
| `ATR` | `atr_{period}` | `period=14` | Average true range |
| `VWAP` | `vwap` | none | Session VWAP, resets daily |
| `ZScore` | `zscore_{period}` | `period=20` | Rolling z-score of close |
| `BollingerWidth` | `bb_width_{period}` | `period=20, num_std=2.0` | Band width / middle |
| `Momentum` | `momentum_{period}` | `period=10` | N-bar return |
| `DonchianHigh` | `donchian_high_{period}` | `period=20` | Highest high over N bars |
| `DonchianLow` | `donchian_low_{period}` | `period=20` | Lowest low over N bars |
| `MACD` | `macd_hist` | `fast=12, slow=26, signal=9` | MACD histogram |

New indicators: subclass `Indicator`, implement `name` property and `compute(df) -> pd.Series`.

## Contract Specs

Defined in `config/futures_specs.yaml`. 28 contracts: ES, NQ, YM, RTY, CL, NG, RB, HO, GC, SI, HG, PL, ZB, ZN, ZF, ZT, ZC, ZS, ZW, ZL, CT, KC, SB, CC, EUR, JPY, GBP, AUD.

Key fields: `multiplier`, `tick_size`, `tick_value`, `margin_initial`, `margin_maintenance`, `commission_per_side`, `slippage_ticks`.

## Data Sources

- **Yahoo Finance** (`source="yahoo"`): Free. 5-min data limited to last 60 days.
- **CSV** (`source="csv"`): Reads `data/raw/{SYMBOL}.csv`. Expects datetime index + OHLCV.
- **Parquet** (`source="parquet"`): Same as CSV but faster for large files.

All sources normalize to: lowercase `open, high, low, close, volume` columns, UTC `DatetimeIndex`, sorted ascending, no duplicates.

## Evaluation Metrics

Returned in `BacktestResult.metrics` dict:

**Returns:** `total_return`, `total_pnl`, `volatility_ann`
**Risk-adjusted:** `sharpe_ratio`, `sortino_ratio`, `calmar_ratio`, `max_drawdown`
**Trade stats:** `num_trades`, `win_rate`, `profit_factor`, `avg_trade_pnl`, `avg_winner`, `avg_loser`, `largest_win`, `largest_loss`, `risk_reward`, `avg_bars_held`, `max_consecutive_losses`

Annualization auto-detects from bar frequency (1m, 5m, 15m, 1h, daily).

## Key Classes

| Class | Module | Purpose |
|-------|--------|---------|
| `ContractSpec` | `contracts.py` | Immutable contract metadata + PnL/margin calculations |
| `Indicator` | `indicators.py` | ABC for indicators. Implement `name` + `compute(df)` |
| `IndicatorBook` | `indicators.py` | Pre-computed indicators with typed access by instance |
| `AlphaModel` | `strategy.py` | ABC. Implement `on_bar()`, `indicators()`, `name` |
| `TargetPosition` | `strategy.py` | Dataclass: symbol, direction (+1/-1/0), strength |
| `Order` | `engine.py` | Dataclass: market/limit/stop order with TIF |
| `Fill` | `engine.py` | Dataclass: executed fill with price, commission, slippage |
| `FillSimulator` | `engine.py` | Simulates fills against bar OHLCV |
| `Portfolio` | `engine.py` | Cash + position + equity curve + trade history |
| `TradeRecord` | `engine.py` | Completed round-trip: entry/exit, PnL, bars held |
| `BacktestConfig` | `engine.py` | Backtest parameters (symbol, dates, interval, capital) |
| `BacktestResult` | `engine.py` | Output: equity curve, trades, fills, metrics, factors |
| `Engine` | `engine.py` | Bar-by-bar simulation loop |
| `Evaluator` | `evaluation.py` | Static methods for metrics + reports + plotting |
