# Futures Backtesting Framework

Event-driven intraday futures backtesting system for US futures (ES, NQ, CL, GC). Built for iterative quantitative strategy research: data → factors → signals → backtest → evaluation → refinement.

## Quick Start

```bash
# Install dependencies
pip install pandas numpy matplotlib scipy yfinance pyyaml pyarrow

# Run sample strategy (ES mean reversion, last 2 weeks, 5-min bars)
python run_backtest.py

# Different contract / interval
python run_backtest.py --symbol NQ --interval 1m --start 2026-03-15 --end 2026-03-22

# Parameter sweep optimization
python run_backtest.py --optimize

# Load from local CSV instead of Yahoo
python run_backtest.py --source csv --data-path data/raw

# Save chart without displaying
python run_backtest.py --no-plot --save-plot results.png
```

## Architecture

```
config/futures_specs.yaml    Contract specs (multiplier, tick, margin, commission)
src/
  contracts.py               ContractSpec dataclass + YAML loader
  data_loader.py             Yahoo, CSV, Parquet loaders → normalized OHLCV DataFrame
  factors.py                 Factor ABC + builtins + FactorPipeline
  signals.py                 Signal dataclass + generators (threshold, crossover)
  orders.py                  Order/Fill dataclasses + FillSimulator (market, limit, stop)
  portfolio.py               Position tracking, PnL, margin, trade records
  strategy.py                Strategy ABC (on_bar, get_factors)
  engine.py                  Bar-by-bar backtest loop
  evaluation.py              Metrics (Sharpe, Sortino, MDD, etc.) + 4-panel plot
  optimization.py            Grid parameter sweep + walk-forward optimizer
strategies/
  mean_reversion_es.py       Sample: VWAP z-score mean reversion on ES
run_backtest.py              CLI entry point
```

### Data Flow

```
Data Source (Yahoo/CSV/Parquet)
  → Normalized OHLCV DataFrame (UTC DatetimeIndex)
    → FactorPipeline computes all factor columns
      → Engine bar loop:
          1. Mark-to-market portfolio at bar close
          2. Fill pending orders against current bar
          3. strategy.on_bar() → new Order list
          4. Queue or fill orders (fill_on_next_bar controls timing)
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

Subclass `Strategy`, implement three things:

```python
from src.strategy import Strategy
from src.factors import Factor, RSI, ATR
from src.orders import Order, OrderSide, OrderType

class MyStrategy(Strategy):

    @property
    def name(self) -> str:
        return "my_strategy"

    def get_factors(self) -> list[Factor]:
        """Declare which factors the engine should compute."""
        return [RSI(period=14), ATR(period=14)]

    def on_bar(self, timestamp, bar, factors) -> list[Order]:
        """Called once per bar. Read factors + portfolio state, return orders."""
        rsi = factors["rsi_14"]
        pos = self.portfolio.current_position

        if pos == 0 and rsi < 30:
            return [Order(timestamp, self.symbol, OrderSide.BUY,
                          OrderType.MARKET, quantity=1)]
        if pos > 0 and rsi > 70:
            return [Order(timestamp, self.symbol, OrderSide.SELL,
                          OrderType.MARKET, quantity=1)]
        return []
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

## Available Factors

| Class | Name Pattern | Parameters | Description |
|-------|-------------|------------|-------------|
| `SMA` | `sma_{period}` | `period=20, column="close"` | Simple moving average |
| `EMA` | `ema_{period}` | `period=20, column="close"` | Exponential moving average |
| `RSI` | `rsi_{period}` | `period=14` | Relative strength index (0-100) |
| `ATR` | `atr_{period}` | `period=14` | Average true range |
| `VWAP` | `vwap` | none | Session VWAP, resets daily |
| `ZScore` | `zscore_{period}` | `period=20` | Rolling z-score of close |
| `BollingerBands` | `bb_width_{period}` | `period=20, num_std=2.0` | Band width / middle |
| `Momentum` | `momentum_{period}` | `period=10` | N-bar return |
| `MACD` | `macd_hist` | `fast=12, slow=26, signal=9` | MACD histogram |

New factors: subclass `Factor`, implement `name` property and `compute(df) -> pd.Series`.

## Contract Specs

Defined in `config/futures_specs.yaml`. Currently: ES, NQ, CL, GC. Add new contracts by appending to the YAML — no code changes needed.

Key fields: `multiplier`, `tick_size`, `tick_value`, `margin_initial`, `margin_maintenance`, `commission_per_side`, `slippage_ticks`.

## Data Sources

- **Yahoo Finance** (`source="yahoo"`): Free. Maps symbols via `YAHOO_SYMBOL_MAP` in `data_loader.py`. 5-min data limited to last 60 days. Daily data available for years.
- **CSV** (`source="csv"`): Reads `data/raw/{SYMBOL}.csv`. Expects datetime index + OHLCV columns.
- **Parquet** (`source="parquet"`): Same as CSV but faster for large files.

All sources normalize to: lowercase `open, high, low, close, volume` columns, UTC `DatetimeIndex`, sorted ascending, no duplicates.

## Optimization

**Parameter sweep** — grid search over strategy params:
```python
from src.optimization import ParameterSweep
sweep = ParameterSweep(
    strategy_cls=MyStrategy, config=config,
    param_grid={"rsi_period": [10, 14, 20], "threshold": [25, 30, 35]},
    metric="sharpe_ratio",
)
result = sweep.run()  # result.best_params, result.best_metric_value
```

**Walk-forward** — rolling in-sample/out-of-sample windows:
```python
from src.optimization import WalkForwardOptimizer
wfo = WalkForwardOptimizer(
    strategy_cls=MyStrategy, config=config,
    param_grid={...},
    in_sample_days=60, out_of_sample_days=20,
)
oos_results = wfo.run()  # list of out-of-sample BacktestResults
```

## Evaluation Metrics

Returned in `BacktestResult.metrics` dict:

**Returns:** `total_return`, `total_pnl`, `volatility_ann`
**Risk-adjusted:** `sharpe_ratio`, `sortino_ratio`, `calmar_ratio`, `max_drawdown`
**Trade stats:** `num_trades`, `win_rate`, `profit_factor`, `avg_trade_pnl`, `avg_winner`, `avg_loser`, `largest_win`, `largest_loss`, `avg_bars_held`, `max_consecutive_losses`

Annualization auto-detects from bar frequency (1m, 5m, 15m, 1h, daily).

## Key Classes Reference

| Class | Module | Purpose |
|-------|--------|---------|
| `ContractSpec` | `contracts.py` | Immutable contract metadata + PnL/margin calculations |
| `Factor` | `factors.py` | ABC for alpha factors. Implement `name` + `compute(df)` |
| `FactorPipeline` | `factors.py` | Runs multiple factors, appends columns to DataFrame |
| `Signal` | `signals.py` | Dataclass: timestamp, symbol, direction (+1/-1/0), strength |
| `Order` | `orders.py` | Dataclass: market/limit/stop order with TIF |
| `Fill` | `orders.py` | Dataclass: executed fill with price, commission, slippage |
| `FillSimulator` | `orders.py` | Simulates fills against bar OHLCV |
| `Position` | `portfolio.py` | Open position: symbol, quantity, avg entry, entry time |
| `TradeRecord` | `portfolio.py` | Completed round-trip: entry/exit, PnL, bars held |
| `Portfolio` | `portfolio.py` | Cash + position + equity curve + trade history |
| `Strategy` | `strategy.py` | ABC. Implement `on_bar()`, `get_factors()`, `name` |
| `Engine` | `engine.py` | Bar-by-bar simulation loop |
| `BacktestConfig` | `engine.py` | Backtest parameters (symbol, dates, interval, capital) |
| `BacktestResult` | `engine.py` | Output: equity curve, trades, fills, metrics, factors |
| `Evaluator` | `evaluation.py` | Static methods for all metrics + plotting + reports |
| `ParameterSweep` | `optimization.py` | Grid search over strategy params |
| `WalkForwardOptimizer` | `optimization.py` | Rolling IS/OOS optimization |
