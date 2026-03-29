# Review: Testing Strategies, Performance, and Data

## Strategies Tested

The codebase implements **6 strategies** across two execution modes (event-driven intraday and vectorized daily):

### 1. Mean Reversion ES (Intraday, Event-Driven)
- **File**: `strategies/mean_reversion_es.py`
- **Logic**: Trades ES on 5-min bars using VWAP z-score. Goes long when price is >2σ below VWAP, short when >2σ above, exits when z-score reverts to ±0.3.
- **Params**: `zscore_period=20`, `entry_threshold=2.0`, `exit_threshold=0.3`
- **Max position**: 1 contract
- **Factors**: VWAP, ZScore(20), ATR(14)

### 2. Time-Series Momentum — TSMOM (Daily, Vectorized)
- **Files**: `strategies/tsmom.py`, `run_all_strategies.py`, `run_robust.py`
- **Logic**: Based on Moskowitz, Ooi & Pedersen (2012). Long if trailing 252-day return > 0, short otherwise. Per-contract, always in market.
- **Tested variants**: Single lookback (252d), blended multi-lookback (21/63/126/252d), TSMOM+Carry composite (60% TSMOM + 40% carry)
- **Factors**: Momentum(lookback), ATR(20)

### 3. MA Crossover + Vol Target (Daily, Vectorized)
- **Files**: `strategies/ma_crossover_vol.py`, `run_all_strategies.py`, `run_robust.py`
- **Logic**: Long when EMA(fast) > EMA(slow), short otherwise. Always in market.
- **Default params**: `fast=8`, `slow=32`
- **Tested variants**: Single pair (8/32), blended 4 speed pairs [(8,21), (16,48), (32,96), (64,192)]
- **Factors**: EMA(fast), EMA(slow), ATR(20)

### 4. Donchian Channel Breakout (Daily, Vectorized)
- **Files**: `strategies/donchian_breakout.py`, `run_all_strategies.py`
- **Logic**: Turtle-style. Enter long on 20-day high breakout, short on 20-day low. Exit long on 10-day low, exit short on 10-day high.
- **Params**: `entry_period=20`, `exit_period=10`
- **Factors**: DonchianHigh(20), DonchianLow(20), DonchianHigh(10), DonchianLow(10), ATR(20)

### 5. Cross-Sectional Momentum (Daily, Multi-Asset)
- **File**: `run_all_strategies.py`
- **Logic**: Monthly rebalance. Rank all contracts by 252-day return, go long top 20%, short bottom 20%. Equal-weight within each bucket.

### 6. Carry / Term Structure (Daily, Multi-Asset)
- **File**: `run_all_strategies.py`
- **Logic**: Monthly rebalance. Uses 21-day annualized return as carry proxy. Long top 20%, short bottom 20%.

---

## Data Used for Testing

| Runner | Timeframe | Period | Contracts | Source |
|--------|-----------|--------|-----------|--------|
| `run_backtest.py` | 5-min | 2026-03-09 to 2026-03-23 | ES only | Yahoo Finance |
| `run_all_strategies.py` | Daily | 2005-01-01 to 2025-12-31 | 27 contracts | Parquet (`data/raw/`) |
| `run_improvements.py` | Daily | 2005-01-01 to 2025-12-31 | 27 contracts | Parquet |
| `run_robust.py` | Daily | 2005-01-01 to 2025-12-31 | 27 contracts | Parquet |
| `run_5min_comparison.py` | 5-min + Daily | 2026-01-09 to 2026-03-23 | 27 contracts | Parquet |

### Contract Universe (28 symbols)

- **Equity Index**: ES, NQ, YM, RTY
- **Energy**: CL, NG, RB, HO
- **Metals**: GC, SI, HG, PL
- **Bonds/Rates**: ZB, ZN, ZF, ZT
- **Grains**: ZC, ZS, ZW, ZL
- **Softs**: CT, KC, SB, CC
- **FX**: EUR, JPY, GBP, AUD

Contract specifications (multiplier, tick size, margin, commission, slippage) defined in `config/futures_specs.yaml`.

### Data Sources
- **Yahoo Finance**: Free, used as default for `run_backtest.py`. 5-min data limited to last 60 days.
- **CSV/Parquet**: Expected at `data/raw/{SYMBOL}_{interval}.parquet`. Used by all multi-strategy runners.
- **Normalization**: All sources normalize to UTC DatetimeIndex, lowercase OHLCV columns, sorted ascending, no duplicates.

**Note**: No pre-computed data or results are stored in the repo. Data must be downloaded/generated before running backtests.

---

## Testing & Improvement Pipeline

### Stage 1: Baseline (`run_all_strategies.py`)

Runs all 5 daily strategies with raw signals, 1-contract positions, no risk management. Produces both portfolio-level (equal-weighted across contracts) and per-contract breakdowns ranked by Sharpe ratio.

### Stage 2: Iterative Improvements (`run_improvements.py`)

Six rounds of progressive enhancement, each compared against baseline:

| Round | Enhancement | Key Settings |
|-------|------------|-------------|
| R0 | Baseline (no improvements) | — |
| R1 | ATR-based vol-normalization | `risk_per_trade=1%` |
| R2 | Vol-norm + trailing stops | `atr_stop_mult=3.0` |
| R3 | Vol-norm + drawdown throttle | Half-size at 10% DD, flat at 20% DD |
| R4 | Vol-norm + stops + DD throttle | Combined R2+R3 |
| R5 | Aggressive sizing (2%) | `risk_per_trade=2%`, `atr_stop=2.5`, wider DD bands |

Risk management tools (from `src/risk.py`):
- **ATR Position Sizing**: `(capital × risk_pct) / (ATR × multiplier)` — equalizes dollar volatility
- **Trailing Stops**: ATR-based, updates with highest/lowest price since entry
- **Drawdown Throttle**: Reduces position size progressively as drawdown deepens
- **Portfolio Vol Target**: Dynamic leverage to maintain target portfolio volatility

### Stage 3: Robust Evaluation (`run_robust.py`)

Anti-overfitting framework with four key techniques:

1. **Multi-lookback signal blending** — Averages signals across 4 horizons (21d, 63d, 126d, 252d for TSMOM; 4 EMA speed pairs for MA crossover) instead of optimizing a single parameter. Sacrifices peak in-sample performance for more stable OOS results.

2. **Deflated Sharpe Ratio (DSR)** — Corrects for multiple testing bias (Bailey & Lopez de Prado, 2014). Tests significance at N=1, 10, 50, 100 trials. A strategy whose DSR p-value > 0.05 at N=50 is not statistically distinguishable from random chance.

3. **Haircut Sharpe Ratio** — Estimates true Sharpe after subtracting expected maximum Sharpe under the null hypothesis.

4. **Anchored Walk-Forward OOS** — Expanding training window (from 2005), 2-year non-overlapping test windows. Reports Sharpe consistency across OOS periods.

Strategies tested in this stage:
- TSMOM single lookback (252d) with vol-norm
- TSMOM blended (21/63/126/252d) with vol-norm
- MA Crossover blended (4 speed pairs) with vol-norm
- TSMOM + Carry composite (60/40 blend) with vol-norm

### Stage 4: Intraday Comparison (`run_5min_comparison.py`)

Compares TSMOM on daily vs 5-minute bars over the same period (Jan–Mar 2026):
- Equivalent lookbacks: 5d, 10d, 21d, 42d (converted to bar counts for 5-min: ×78 bars/day)
- Blended lookback variants for both timeframes
- Per-contract breakdown with correlation analysis between daily and 5-min Sharpe ratios
- Trading characteristics: signal flip frequency, average bars per trade

---

## Performance Evaluation Framework

### Metrics Computed (20+)

| Category | Metrics |
|----------|---------|
| **Returns** | `total_return`, `total_pnl`, `volatility_ann` |
| **Risk-adjusted** | `sharpe_ratio`, `sortino_ratio`, `calmar_ratio`, `max_drawdown` |
| **Trade stats** | `num_trades`, `win_rate`, `profit_factor`, `avg_trade_pnl` |
| **Winners/Losers** | `avg_winner`, `avg_loser`, `largest_win`, `largest_loss`, `risk_reward` |
| **Position** | `avg_bars_held`, `max_consecutive_losses` |

Annualization auto-detects from bar frequency (1m → 98,280 bars/yr, 5m → 19,656, daily → 252).

### Evaluation Dimensions

1. **Portfolio-level**: Equal-weighted across all contracts
2. **Per-contract**: Individual symbol performance, sorted by Sharpe
3. **Cross-round comparison**: Same strategies compared across improvement rounds
4. **Statistical significance**: DSR p-values, minimum backtest length requirements
5. **Out-of-sample stability**: Walk-forward Sharpe consistency across 2-year windows
6. **Timeframe comparison**: Daily vs 5-min with per-contract correlation

### Fill Model (Prevents Lookahead Bias)

- `fill_on_next_bar=True` (default): Orders from bar N fill on bar N+1 open
- Market orders: fill at open ± slippage (adverse direction)
- Limit/stop orders: realistic fill logic against bar OHLC
- Commission and slippage applied per trade from contract specs

---

## Key Architectural Notes

- **Event-driven engine** (`src/engine.py`): Bar-by-bar loop for intraday strategies with full order management
- **Vectorized simulation** (`run_all_strategies.py`): Fast position-series-based PnL for daily strategies
- **Validation module** (`src/validation.py`): Deflated Sharpe, purged K-fold CV, signal blending utilities
- **Optimization** (`src/optimization.py`): Grid parameter sweep + walk-forward optimizer
- **Results are ephemeral**: `results/` is gitignored; all outputs regenerated from data at runtime
