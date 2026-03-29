#!/usr/bin/env python3
"""
Run all high/highest priority strategies across the full futures universe.
Uses vectorized backtesting for speed (daily bars, market orders only).

Strategies:
  1. Time-Series Momentum (TSMOM)       — per-contract, daily
  2. MA Crossover + Vol Target           — per-contract, daily
  3. Donchian Channel Breakout           — per-contract, daily
  4. Cross-Sectional Momentum            — multi-asset, monthly
  5. Carry / Term Structure              — multi-asset, monthly

Usage:
  python run_all_strategies.py                   # run and print
  python run_all_strategies.py --save            # run, print, save to results/baseline/
  python run_all_strategies.py --save --round r1_vol_norm  # save to results/r1_vol_norm/
"""

import argparse
import io
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from src.contracts import load_specs
from src.evaluation import Evaluator

# ============================================================
# Configuration
# ============================================================
DATA_DIR = Path("data/raw")
RESULTS_DIR = Path("results")
START_DATE = "2005-01-01"
END_DATE = "2025-12-31"
INITIAL_CAPITAL = 100_000.0

SYMBOLS = [
    "ES", "NQ", "YM", "RTY",           # equity index
    "CL", "NG", "RB", "HO",            # energy
    "GC", "SI", "HG", "PL",            # metals
    "ZB", "ZN", "ZF", "ZT",            # bonds
    "ZC", "ZS", "ZW", "ZL",            # grains
    "CT", "KC", "SB", "CC",            # softs
    "EUR", "JPY", "GBP", "AUD",        # FX
]


def parse_args():
    p = argparse.ArgumentParser(description="Run all strategies")
    p.add_argument("--save", action="store_true", help="Save results to results/ directory")
    p.add_argument("--round", default="baseline", help="Experiment round name (default: baseline)")
    return p.parse_args()


# ============================================================
# Data Loading
# ============================================================
def load_all_daily() -> dict[str, pd.DataFrame]:
    data = {}
    for sym in SYMBOLS:
        path = DATA_DIR / f"{sym}_1d.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        df = df.loc[START_DATE:END_DATE]
        if len(df) > 252:
            data[sym] = df
    return data


# ============================================================
# Vectorized PnL Simulation
# ============================================================
def simulate_pnl(prices: pd.Series, positions: pd.Series, spec) -> pd.DataFrame:
    """Simulate daily PnL from a position series.

    positions: target position (+1, -1, 0) — applied next day (shifted internally).
    Returns DataFrame with: position, daily_pnl, equity.
    """
    pos = positions.shift(1).fillna(0)
    pos_change = pos.diff().fillna(0)
    price_change = prices.diff().fillna(0)
    gross_pnl = pos * price_change * spec.multiplier
    commission = pos_change.abs() * spec.commission_per_side
    slippage = pos_change.abs() * spec.slippage_ticks * spec.tick_size * spec.multiplier
    net_pnl = gross_pnl - commission - slippage
    equity = INITIAL_CAPITAL + net_pnl.cumsum()
    return pd.DataFrame({
        "position": pos, "daily_pnl": net_pnl, "equity": equity,
    }, index=prices.index)


def _aggregate_portfolio(all_equity, all_pnl):
    """Aggregate per-contract results into portfolio equity/PnL."""
    eq_df = pd.concat(all_equity, axis=1).dropna(how="all")
    pnl_df = pd.concat(all_pnl, axis=1).fillna(0)
    n_active = eq_df.notna().sum(axis=1).clip(lower=1)
    portfolio_pnl = pnl_df.sum(axis=1) / n_active
    portfolio_equity = INITIAL_CAPITAL + portfolio_pnl.cumsum()
    return portfolio_equity, portfolio_pnl


# ============================================================
# Strategy 1: Time-Series Momentum (TSMOM)
# ============================================================
def strategy_tsmom(data, specs, lookback=252):
    all_equity, all_pnl = [], []
    for sym, df in data.items():
        if sym not in specs or len(df) < lookback + 10:
            continue
        ret = df["close"].pct_change(lookback)
        position = ret.apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
        position[ret.isna()] = 0
        result = simulate_pnl(df["close"], position, specs[sym])
        all_equity.append(result["equity"].rename(sym))
        all_pnl.append(result["daily_pnl"].rename(sym))
    eq, pnl = _aggregate_portfolio(all_equity, all_pnl)
    return Evaluator.compute_metrics_from_equity(eq, pnl), eq


# ============================================================
# Strategy 2: MA Crossover + Vol Target
# ============================================================
def strategy_ma_crossover(data, specs, fast=8, slow=32):
    all_equity, all_pnl = [], []
    for sym, df in data.items():
        if sym not in specs or len(df) < slow + 10:
            continue
        fast_ema = df["close"].ewm(span=fast, adjust=False).mean()
        slow_ema = df["close"].ewm(span=slow, adjust=False).mean()
        position = pd.Series(0, index=df.index, dtype=float)
        position[fast_ema > slow_ema] = 1
        position[fast_ema < slow_ema] = -1
        position.iloc[:slow] = 0
        result = simulate_pnl(df["close"], position, specs[sym])
        all_equity.append(result["equity"].rename(sym))
        all_pnl.append(result["daily_pnl"].rename(sym))
    eq, pnl = _aggregate_portfolio(all_equity, all_pnl)
    return Evaluator.compute_metrics_from_equity(eq, pnl), eq


# ============================================================
# Strategy 3: Donchian Channel Breakout
# ============================================================
def strategy_donchian(data, specs, entry_period=20, exit_period=10):
    all_equity, all_pnl = [], []
    for sym, df in data.items():
        if sym not in specs or len(df) < entry_period + 10:
            continue
        high_entry = df["high"].rolling(entry_period).max().shift(1)
        low_entry = df["low"].rolling(entry_period).min().shift(1)
        high_exit = df["high"].rolling(exit_period).max().shift(1)
        low_exit = df["low"].rolling(exit_period).min().shift(1)
        position = pd.Series(0.0, index=df.index)
        prev_pos = 0.0
        for i in range(entry_period, len(df)):
            close = df["close"].iloc[i]
            if prev_pos == 0:
                if close >= high_entry.iloc[i]:
                    prev_pos = 1.0
                elif close <= low_entry.iloc[i]:
                    prev_pos = -1.0
            elif prev_pos > 0:
                if close <= low_exit.iloc[i]:
                    prev_pos = 0.0
            elif prev_pos < 0:
                if close >= high_exit.iloc[i]:
                    prev_pos = 0.0
            position.iloc[i] = prev_pos
        result = simulate_pnl(df["close"], position, specs[sym])
        all_equity.append(result["equity"].rename(sym))
        all_pnl.append(result["daily_pnl"].rename(sym))
    eq, pnl = _aggregate_portfolio(all_equity, all_pnl)
    return Evaluator.compute_metrics_from_equity(eq, pnl), eq


# ============================================================
# Strategy 4: Cross-Sectional Momentum
# ============================================================
def strategy_xs_momentum(data, specs, lookback=252, top_pct=0.2):
    closes = pd.DataFrame({sym: df["close"] for sym, df in data.items() if sym in specs})
    closes = closes.dropna(how="all")
    returns_lookback = closes.pct_change(lookback)
    monthly = returns_lookback.resample("ME").last()
    positions = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)

    for date in monthly.index:
        row = monthly.loc[date].dropna()
        if len(row) < 5:
            continue
        n = len(row)
        n_top = max(1, int(n * top_pct))
        n_bottom = max(1, int(n * top_pct))
        ranked = row.rank(ascending=True)
        longs = ranked.nlargest(n_top).index
        shorts = ranked.nsmallest(n_bottom).index
        next_month_end = monthly.index[monthly.index > date]
        if len(next_month_end) > 0:
            mask = (closes.index > date) & (closes.index <= next_month_end[0])
        else:
            mask = closes.index > date
        for sym in longs:
            positions.loc[mask, sym] = 1.0 / n_top
        for sym in shorts:
            positions.loc[mask, sym] = -1.0 / n_bottom

    all_pnl = []
    for sym in closes.columns:
        if sym not in specs:
            continue
        spec = specs[sym]
        pos = positions[sym]
        price_change = closes[sym].diff().fillna(0)
        gross_pnl = pos.shift(1).fillna(0) * price_change * spec.multiplier
        pos_change = pos.diff().fillna(0)
        cost = pos_change.abs() * (spec.commission_per_side +
               spec.slippage_ticks * spec.tick_size * spec.multiplier)
        all_pnl.append((gross_pnl - cost).rename(sym))

    pnl_df = pd.concat(all_pnl, axis=1).fillna(0)
    n_active = (positions != 0).sum(axis=1).clip(lower=1)
    portfolio_pnl = pnl_df.sum(axis=1) / n_active
    portfolio_equity = (INITIAL_CAPITAL + portfolio_pnl.cumsum()).dropna()
    return Evaluator.compute_metrics_from_equity(portfolio_equity, portfolio_pnl), portfolio_equity


# ============================================================
# Strategy 5: Carry / Term Structure
# ============================================================
def strategy_carry(data, specs, short_lookback=21, top_pct=0.2):
    closes = pd.DataFrame({sym: df["close"] for sym, df in data.items() if sym in specs})
    closes = closes.dropna(how="all")
    carry_signal = closes.pct_change(short_lookback) * (252 / short_lookback)
    monthly = carry_signal.resample("ME").last()
    positions = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)

    for date in monthly.index:
        row = monthly.loc[date].dropna()
        if len(row) < 5:
            continue
        n = len(row)
        n_top = max(1, int(n * top_pct))
        n_bottom = max(1, int(n * top_pct))
        ranked = row.rank(ascending=True)
        longs = ranked.nlargest(n_top).index
        shorts = ranked.nsmallest(n_bottom).index
        next_month_end = monthly.index[monthly.index > date]
        if len(next_month_end) > 0:
            mask = (closes.index > date) & (closes.index <= next_month_end[0])
        else:
            mask = closes.index > date
        for sym in longs:
            positions.loc[mask, sym] = 1.0 / n_top
        for sym in shorts:
            positions.loc[mask, sym] = -1.0 / n_bottom

    all_pnl = []
    for sym in closes.columns:
        if sym not in specs:
            continue
        spec = specs[sym]
        pos = positions[sym]
        price_change = closes[sym].diff().fillna(0)
        gross_pnl = pos.shift(1).fillna(0) * price_change * spec.multiplier
        pos_change = pos.diff().fillna(0)
        cost = pos_change.abs() * (spec.commission_per_side +
               spec.slippage_ticks * spec.tick_size * spec.multiplier)
        all_pnl.append((gross_pnl - cost).rename(sym))

    pnl_df = pd.concat(all_pnl, axis=1).fillna(0)
    n_active = (positions != 0).sum(axis=1).clip(lower=1)
    portfolio_pnl = pnl_df.sum(axis=1) / n_active
    portfolio_equity = (INITIAL_CAPITAL + portfolio_pnl.cumsum()).dropna()
    return Evaluator.compute_metrics_from_equity(portfolio_equity, portfolio_pnl), portfolio_equity


# ============================================================
# Per-Contract Breakdown
# ============================================================
def per_contract_results(data, specs, strategy_name, **kwargs):
    rows = []
    for sym, df in sorted(data.items()):
        if sym not in specs or len(df) < 260:
            continue
        spec = specs[sym]

        if strategy_name == "tsmom":
            lookback = kwargs.get("lookback", 252)
            ret = df["close"].pct_change(lookback)
            position = ret.apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
            position[ret.isna()] = 0
        elif strategy_name == "ma_crossover":
            fast, slow = kwargs.get("fast", 8), kwargs.get("slow", 32)
            fast_ema = df["close"].ewm(span=fast, adjust=False).mean()
            slow_ema = df["close"].ewm(span=slow, adjust=False).mean()
            position = pd.Series(0, index=df.index, dtype=float)
            position[fast_ema > slow_ema] = 1
            position[fast_ema < slow_ema] = -1
            position.iloc[:slow] = 0
        elif strategy_name == "donchian":
            entry_p, exit_p = kwargs.get("entry_period", 20), kwargs.get("exit_period", 10)
            high_entry = df["high"].rolling(entry_p).max().shift(1)
            low_entry = df["low"].rolling(entry_p).min().shift(1)
            high_exit = df["high"].rolling(exit_p).max().shift(1)
            low_exit = df["low"].rolling(exit_p).min().shift(1)
            position = pd.Series(0.0, index=df.index)
            prev_pos = 0.0
            for i in range(entry_p, len(df)):
                c = df["close"].iloc[i]
                if prev_pos == 0:
                    if c >= high_entry.iloc[i]: prev_pos = 1.0
                    elif c <= low_entry.iloc[i]: prev_pos = -1.0
                elif prev_pos > 0:
                    if c <= low_exit.iloc[i]: prev_pos = 0.0
                elif prev_pos < 0:
                    if c >= high_exit.iloc[i]: prev_pos = 0.0
                position.iloc[i] = prev_pos
        else:
            continue

        result = simulate_pnl(df["close"], position, spec)
        m = Evaluator.compute_metrics_from_equity(result["equity"], result["daily_pnl"])
        m["symbol"] = sym
        m["name"] = spec.name
        rows.append(m)

    return pd.DataFrame(rows)


# ============================================================
# Save Results
# ============================================================
def save_results(round_name, strategies, equity_curves, per_contract_dfs, output_text):
    """Save all results to results/{round_name}/."""
    round_dir = RESULTS_DIR / round_name
    (round_dir / "per_contract").mkdir(parents=True, exist_ok=True)
    (round_dir / "equity_curves").mkdir(parents=True, exist_ok=True)

    # 1. Summary text
    (round_dir / "summary.txt").write_text(output_text)

    # 2. Portfolio metrics CSV
    rows = []
    for name, m in strategies.items():
        row = {"strategy": name}
        row.update(m)
        rows.append(row)
    portfolio_df = pd.DataFrame(rows)
    portfolio_df.to_csv(round_dir / "portfolio_metrics.csv", index=False)

    # 3. Per-contract CSVs
    for strat_name, pc_df in per_contract_dfs.items():
        pc_df.to_csv(round_dir / "per_contract" / f"{strat_name}.csv", index=False)

    # 4. Equity curves
    for strat_name, eq in equity_curves.items():
        eq_df = eq.to_frame(name="equity")
        eq_df.to_csv(round_dir / "equity_curves" / f"{strat_name}.csv")

    # 5. Append to comparison.csv
    comp_path = RESULTS_DIR / "comparison.csv"
    for name, m in strategies.items():
        row = {"round": round_name, "strategy": name, "timestamp": datetime.now().isoformat()}
        row.update(m)
        comp_row = pd.DataFrame([row])
        if comp_path.exists():
            comp_row.to_csv(comp_path, mode="a", header=False, index=False)
        else:
            comp_row.to_csv(comp_path, index=False)

    # 6. Append to experiment log
    log_path = RESULTS_DIR / "experiments.md"
    if not log_path.exists():
        log_path.write_text("# Experiment Log\n\n")

    with open(log_path, "a") as f:
        f.write(f"\n## {round_name} — {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
        f.write(f"- Period: {START_DATE} to {END_DATE}\n")
        f.write(f"- Capital: ${INITIAL_CAPITAL:,.0f}\n")
        f.write(f"- Contracts: {len(SYMBOLS)}\n\n")
        f.write("| Strategy | Sharpe | Sortino | MaxDD | WinRate | R:R | PF |\n")
        f.write("|----------|--------|---------|-------|---------|-----|----|\n")
        for name, m in strategies.items():
            f.write(
                f"| {name} | {m['sharpe']:.3f} | {m['sortino']:.3f} | "
                f"{m['max_dd']:.1%} | {m['win_rate']:.1%} | "
                f"{m['risk_reward']:.2f} | {m['profit_factor']:.2f} |\n"
            )
        f.write("\n")

    print(f"\n  Results saved to {round_dir}/")


# ============================================================
# Main
# ============================================================
def main():
    args = parse_args()

    # Capture output for saving
    output = io.StringIO()

    def tee(msg=""):
        print(msg)
        output.write(msg + "\n")

    tee("=" * 100)
    tee("  FUTURES STRATEGY BACKTEST — ALL CONTRACTS")
    tee(f"  Period: {START_DATE} to {END_DATE}")
    tee(f"  Initial Capital: ${INITIAL_CAPITAL:,.0f} per contract")
    tee("=" * 100)

    tee("\nLoading data...")
    data = load_all_daily()
    specs = load_specs()
    tee(f"  Loaded {len(data)} contracts")
    available = [s for s in data if s in specs]
    tee(f"  With specs: {len(available)} contracts")
    tee(f"  Date range: {min(df.index.min() for df in data.values()).date()} "
        f"to {max(df.index.max() for df in data.values()).date()}")

    # --------------------------------------------------------
    # Run all strategies
    # --------------------------------------------------------
    strategies = {}
    equity_curves = {}

    tee("\n[1/5] Time-Series Momentum (TSMOM)...")
    strategies["TSMOM"], equity_curves["tsmom"] = strategy_tsmom(data, specs)

    tee("[2/5] MA Crossover (EMA 8/32)...")
    strategies["MA Crossover"], equity_curves["ma_crossover"] = strategy_ma_crossover(data, specs)

    tee("[3/5] Donchian Breakout (20/10)...")
    strategies["Donchian"], equity_curves["donchian"] = strategy_donchian(data, specs)

    tee("[4/5] Cross-Sectional Momentum...")
    strategies["XS Momentum"], equity_curves["xs_momentum"] = strategy_xs_momentum(data, specs)

    tee("[5/5] Carry / Term Structure...")
    strategies["Carry"], equity_curves["carry"] = strategy_carry(data, specs)

    # --------------------------------------------------------
    # Portfolio-Level Results
    # --------------------------------------------------------
    tee("\n" + "=" * 100)
    tee("  PORTFOLIO-LEVEL RESULTS (Equal-Weighted Across All Contracts)")
    tee("=" * 100)

    header = (
        f"{'Strategy':<20} {'Return':>10} {'PnL ($)':>12} "
        f"{'Sharpe':>8} {'Sortino':>8} {'MaxDD':>8} "
        f"{'Calmar':>8} {'Vol':>8} {'WinRate':>8} {'PF':>8} "
        f"{'AvgWin':>10} {'AvgLoss':>10} {'R:R':>6}"
    )
    tee(f"\n{header}")
    tee("-" * len(header))

    for name, m in strategies.items():
        tee(
            f"{name:<20} "
            f"{m['total_return']:>9.1%} "
            f"{m['total_pnl']:>12,.0f} "
            f"{m['sharpe']:>8.3f} "
            f"{m['sortino']:>8.3f} "
            f"{m['max_dd']:>8.1%} "
            f"{m['calmar']:>8.3f} "
            f"{m['ann_vol']:>8.1%} "
            f"{m['win_rate']:>8.1%} "
            f"{m['profit_factor']:>8.2f} "
            f"{m['avg_win']:>10,.2f} "
            f"{m['avg_loss']:>10,.2f} "
            f"{m['risk_reward']:>6.2f}"
        )

    # --------------------------------------------------------
    # Per-Contract Breakdown
    # --------------------------------------------------------
    per_contract_dfs = {}

    for strat_name, strat_label, strat_kwargs in [
        ("tsmom", "TSMOM", {"lookback": 252}),
        ("ma_crossover", "MA Crossover", {"fast": 8, "slow": 32}),
        ("donchian", "Donchian", {"entry_period": 20, "exit_period": 10}),
    ]:
        tee(f"\n\n{'=' * 100}")
        tee(f"  PER-CONTRACT: {strat_label}")
        tee(f"{'=' * 100}")

        pc = per_contract_results(data, specs, strat_name, **strat_kwargs)
        per_contract_dfs[strat_name] = pc
        if pc.empty:
            tee("  No results.")
            continue

        pc = pc.sort_values("sharpe", ascending=False)

        header = (
            f"{'Symbol':<6} {'Name':<22} {'Return':>10} {'PnL ($)':>12} "
            f"{'Sharpe':>8} {'Sortino':>8} {'MaxDD':>8} "
            f"{'WinRate':>8} {'AvgWin':>10} {'AvgLoss':>10} {'R:R':>6}"
        )
        tee(f"\n{header}")
        tee("-" * len(header))

        for _, row in pc.iterrows():
            tee(
                f"{row['symbol']:<6} "
                f"{row['name']:<22} "
                f"{row['total_return']:>9.1%} "
                f"{row['total_pnl']:>12,.0f} "
                f"{row['sharpe']:>8.3f} "
                f"{row['sortino']:>8.3f} "
                f"{row['max_dd']:>8.1%} "
                f"{row['win_rate']:>8.1%} "
                f"{row['avg_win']:>10,.2f} "
                f"{row['avg_loss']:>10,.2f} "
                f"{row['risk_reward']:>6.2f}"
            )

        tee(f"\n  Contracts with Sharpe > 0: {(pc['sharpe'] > 0).sum()}/{len(pc)}")
        tee(f"  Average Sharpe: {pc['sharpe'].mean():.3f}")
        tee(f"  Median Sharpe:  {pc['sharpe'].median():.3f}")
        tee(f"  Best:  {pc.iloc[0]['symbol']} ({pc.iloc[0]['sharpe']:.3f})")
        tee(f"  Worst: {pc.iloc[-1]['symbol']} ({pc.iloc[-1]['sharpe']:.3f})")

    tee(f"\n{'=' * 100}")
    tee("  DONE")
    tee(f"{'=' * 100}")

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------
    if args.save:
        save_results(args.round, strategies, equity_curves, per_contract_dfs, output.getvalue())


if __name__ == "__main__":
    main()
