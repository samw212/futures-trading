#!/usr/bin/env python3
"""
Iterative strategy improvement runner.

Applies improvements in rounds, comparing each to baseline:
  Round 1: Vol-normalization (ATR-based position sizing)
  Round 2: Risk management (trailing stops + drawdown throttle)
  Round 3: Combined (vol-norm + risk mgmt + portfolio vol target)

Usage:
  python run_improvements.py                     # run all rounds, print comparison
  python run_improvements.py --save              # also save to results/
  python run_improvements.py --round r1_vol_norm # run specific round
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

from src.contracts import ContractSpec, load_specs
from src.evaluation import Evaluator
from src.risk import (
    atr_position_size,
    drawdown_throttle,
    portfolio_vol_target,
    trailing_stop,
)

# ============================================================
# Configuration
# ============================================================
DATA_DIR = Path("data/raw")
RESULTS_DIR = Path("results")
START_DATE = "2005-01-01"
END_DATE = "2025-12-31"
INITIAL_CAPITAL = 100_000.0

SYMBOLS = [
    "ES", "NQ", "YM", "RTY",
    "CL", "NG", "RB", "HO",
    "GC", "SI", "HG", "PL",
    "ZB", "ZN", "ZF", "ZT",
    "ZC", "ZS", "ZW", "ZL",
    "CT", "KC", "SB", "CC",
    "EUR", "JPY", "GBP", "AUD",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--save", action="store_true")
    p.add_argument("--round", default=None, help="Run specific round only")
    return p.parse_args()


def load_all_daily():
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
# ATR computation (standalone, no Factor class dependency)
# ============================================================
def compute_atr(df: pd.DataFrame, period: int = 20) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low, (high - prev_close).abs(), (low - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


# ============================================================
# PnL Simulation (supports fractional position sizing)
# ============================================================
def simulate_pnl(prices, positions, spec, capital=INITIAL_CAPITAL):
    """positions can be fractional (e.g., 0.5 contracts from vol-sizing)."""
    pos = positions.shift(1).fillna(0)
    pos_change = pos.diff().fillna(0)
    price_change = prices.diff().fillna(0)
    gross_pnl = pos * price_change * spec.multiplier
    commission = pos_change.abs() * spec.commission_per_side
    slippage = pos_change.abs() * spec.slippage_ticks * spec.tick_size * spec.multiplier
    net_pnl = gross_pnl - commission - slippage
    equity = capital + net_pnl.cumsum()
    return pd.DataFrame({
        "position": pos, "daily_pnl": net_pnl, "equity": equity,
    }, index=prices.index)


def _aggregate(all_equity, all_pnl):
    eq_df = pd.concat(all_equity, axis=1).dropna(how="all")
    pnl_df = pd.concat(all_pnl, axis=1).fillna(0)
    n_active = eq_df.notna().sum(axis=1).clip(lower=1)
    pnl = pnl_df.sum(axis=1) / n_active
    eq = INITIAL_CAPITAL + pnl.cumsum()
    return eq, pnl


# ============================================================
# Signal generators (raw direction, no sizing)
# ============================================================
def signal_tsmom(df, lookback=252):
    ret = df["close"].pct_change(lookback)
    sig = ret.apply(lambda x: 1.0 if x > 0 else (-1.0 if x < 0 else 0.0))
    sig[ret.isna()] = 0
    return sig


def signal_ma_crossover(df, fast=8, slow=32):
    fast_ema = df["close"].ewm(span=fast, adjust=False).mean()
    slow_ema = df["close"].ewm(span=slow, adjust=False).mean()
    sig = pd.Series(0.0, index=df.index)
    sig[fast_ema > slow_ema] = 1.0
    sig[fast_ema < slow_ema] = -1.0
    sig.iloc[:slow] = 0
    return sig


def signal_donchian(df, entry_period=20, exit_period=10):
    high_entry = df["high"].rolling(entry_period).max().shift(1)
    low_entry = df["low"].rolling(entry_period).min().shift(1)
    high_exit = df["high"].rolling(exit_period).max().shift(1)
    low_exit = df["low"].rolling(exit_period).min().shift(1)
    pos = pd.Series(0.0, index=df.index)
    prev = 0.0
    for i in range(entry_period, len(df)):
        c = df["close"].iloc[i]
        if prev == 0:
            if c >= high_entry.iloc[i]: prev = 1.0
            elif c <= low_entry.iloc[i]: prev = -1.0
        elif prev > 0:
            if c <= low_exit.iloc[i]: prev = 0.0
        elif prev < 0:
            if c >= high_exit.iloc[i]: prev = 0.0
        pos.iloc[i] = prev
    return pos


def signal_xs_momentum(data, specs, closes, lookback=252, top_pct=0.2):
    """Returns positions DataFrame for cross-sectional momentum."""
    returns_lb = closes.pct_change(lookback)
    monthly = returns_lb.resample("ME").last()
    positions = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    for date in monthly.index:
        row = monthly.loc[date].dropna()
        if len(row) < 5:
            continue
        n = len(row)
        n_top = max(1, int(n * top_pct))
        ranked = row.rank(ascending=True)
        longs = ranked.nlargest(n_top).index
        shorts = ranked.nsmallest(n_top).index
        nm = monthly.index[monthly.index > date]
        mask = (closes.index > date) & (closes.index <= nm[0]) if len(nm) > 0 else (closes.index > date)
        for s in longs:
            positions.loc[mask, s] = 1.0 / n_top
        for s in shorts:
            positions.loc[mask, s] = -1.0 / n_top
    return positions


def signal_carry(data, specs, closes, short_lookback=21, top_pct=0.2):
    """Returns positions DataFrame for carry strategy."""
    carry_sig = closes.pct_change(short_lookback) * (252 / short_lookback)
    monthly = carry_sig.resample("ME").last()
    positions = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    for date in monthly.index:
        row = monthly.loc[date].dropna()
        if len(row) < 5:
            continue
        n = len(row)
        n_top = max(1, int(n * top_pct))
        ranked = row.rank(ascending=True)
        longs = ranked.nlargest(n_top).index
        shorts = ranked.nsmallest(n_top).index
        nm = monthly.index[monthly.index > date]
        mask = (closes.index > date) & (closes.index <= nm[0]) if len(nm) > 0 else (closes.index > date)
        for s in longs:
            positions.loc[mask, s] = 1.0 / n_top
        for s in shorts:
            positions.loc[mask, s] = -1.0 / n_top
    return positions


# ============================================================
# Run strategies with configurable improvements
# ============================================================
def run_single_asset_strategy(
    data, specs, signal_fn,
    vol_normalize=False,
    use_trailing_stop=False,
    use_dd_throttle=False,
    atr_stop_mult=2.0,
    dd_half=0.10,
    dd_flat=0.20,
    risk_per_trade=0.01,
):
    """Run a single-asset strategy across all contracts with optional improvements."""
    all_equity, all_pnl = [], []

    for sym, df in data.items():
        if sym not in specs or len(df) < 260:
            continue
        spec = specs[sym]
        raw_signal = signal_fn(df)

        # 1. Vol-normalization: scale position by ATR-based sizing
        if vol_normalize:
            size = atr_position_size(df, spec, INITIAL_CAPITAL, risk_per_trade)
            positions = raw_signal * size
        else:
            positions = raw_signal

        # 2. Trailing stop
        if use_trailing_stop:
            atr = compute_atr(df, 20)
            # Trailing stop operates on the direction only, then re-apply sizing
            direction = positions.apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
            stopped_dir = trailing_stop(df["close"], direction, atr, atr_stop_mult)
            if vol_normalize:
                size = atr_position_size(df, spec, INITIAL_CAPITAL, risk_per_trade)
                positions = stopped_dir * size
            else:
                positions = stopped_dir

        # Simulate PnL
        result = simulate_pnl(df["close"], positions, spec)

        # 3. Drawdown throttle (applied to equity curve)
        if use_dd_throttle:
            positions_adj = drawdown_throttle(
                result["equity"], positions, dd_half, dd_flat
            )
            result = simulate_pnl(df["close"], positions_adj, spec)

        all_equity.append(result["equity"].rename(sym))
        all_pnl.append(result["daily_pnl"].rename(sym))

    eq, pnl = _aggregate(all_equity, all_pnl)
    return Evaluator.compute_metrics_from_equity(eq, pnl), eq, pnl


def run_multi_asset_strategy(
    data, specs, signal_fn, closes,
    vol_normalize=False,
    use_dd_throttle=False,
    dd_half=0.10,
    dd_flat=0.20,
):
    """Run a multi-asset (cross-sectional) strategy with optional improvements."""
    positions = signal_fn(data, specs, closes)

    # Vol-normalize each contract
    if vol_normalize:
        for sym in positions.columns:
            if sym not in data or sym not in specs:
                continue
            df = data[sym]
            size = atr_position_size(df, specs[sym], INITIAL_CAPITAL, 0.01)
            # Align indices
            common = positions.index.intersection(size.index)
            positions.loc[common, sym] = positions.loc[common, sym] * size.loc[common]

    # Compute PnL
    all_pnl = []
    for sym in positions.columns:
        if sym not in specs or sym not in data:
            continue
        spec = specs[sym]
        price_change = closes[sym].diff().fillna(0)
        pos = positions[sym].shift(1).fillna(0)
        pos_change = positions[sym].diff().fillna(0)
        gross_pnl = pos * price_change * spec.multiplier
        cost = pos_change.abs() * (spec.commission_per_side +
               spec.slippage_ticks * spec.tick_size * spec.multiplier)
        all_pnl.append((gross_pnl - cost).rename(sym))

    pnl_df = pd.concat(all_pnl, axis=1).fillna(0)
    n_active = (positions != 0).sum(axis=1).clip(lower=1)
    portfolio_pnl = pnl_df.sum(axis=1) / n_active
    portfolio_equity = (INITIAL_CAPITAL + portfolio_pnl.cumsum()).dropna()

    # Drawdown throttle
    if use_dd_throttle:
        scale = pd.Series(1.0, index=portfolio_equity.index)
        peak = portfolio_equity.cummax()
        dd = (portfolio_equity - peak) / peak
        scale[dd <= -dd_half] = 0.5
        scale[dd <= -dd_flat] = 0.0
        portfolio_pnl = portfolio_pnl * scale
        portfolio_equity = (INITIAL_CAPITAL + portfolio_pnl.cumsum()).dropna()

    return Evaluator.compute_metrics_from_equity(portfolio_equity, portfolio_pnl), portfolio_equity, portfolio_pnl


# ============================================================
# Run a full experiment round
# ============================================================
def run_round(data, specs, closes, round_config):
    """Run all 5 strategies with given configuration. Returns dict of metrics."""
    cfg = round_config
    results = {}

    # Single-asset strategies
    for name, sig_fn in [
        ("TSMOM", signal_tsmom),
        ("MA Crossover", signal_ma_crossover),
        ("Donchian", signal_donchian),
    ]:
        m, eq, pnl = run_single_asset_strategy(
            data, specs, sig_fn,
            vol_normalize=cfg.get("vol_normalize", False),
            use_trailing_stop=cfg.get("trailing_stop", False),
            use_dd_throttle=cfg.get("dd_throttle", False),
            atr_stop_mult=cfg.get("atr_stop_mult", 2.0),
            dd_half=cfg.get("dd_half", 0.10),
            dd_flat=cfg.get("dd_flat", 0.20),
            risk_per_trade=cfg.get("risk_per_trade", 0.01),
        )
        results[name] = {"metrics": m, "equity": eq}

    # Multi-asset strategies
    for name, sig_fn in [
        ("XS Momentum", signal_xs_momentum),
        ("Carry", signal_carry),
    ]:
        m, eq, pnl = run_multi_asset_strategy(
            data, specs, sig_fn, closes,
            vol_normalize=cfg.get("vol_normalize", False),
            use_dd_throttle=cfg.get("dd_throttle", False),
            dd_half=cfg.get("dd_half", 0.10),
            dd_flat=cfg.get("dd_flat", 0.20),
        )
        results[name] = {"metrics": m, "equity": eq}

    return results


# ============================================================
# Display & Save
# ============================================================
def print_round(round_name, results, output):
    def tee(msg=""):
        print(msg)
        output.write(msg + "\n")

    tee(f"\n{'=' * 120}")
    tee(f"  {round_name}")
    tee(f"{'=' * 120}")

    header = (
        f"{'Strategy':<20} {'Return':>10} {'PnL ($)':>12} "
        f"{'Sharpe':>8} {'Sortino':>8} {'MaxDD':>8} "
        f"{'Calmar':>8} {'Vol':>8} {'WinRate':>8} {'PF':>8} "
        f"{'AvgWin':>10} {'AvgLoss':>10} {'R:R':>6}"
    )
    tee(f"\n{header}")
    tee("-" * len(header))

    for name in ["TSMOM", "MA Crossover", "Donchian", "XS Momentum", "Carry"]:
        if name not in results:
            continue
        m = results[name]["metrics"]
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


def print_comparison(all_rounds, output):
    def tee(msg=""):
        print(msg)
        output.write(msg + "\n")

    tee(f"\n\n{'=' * 120}")
    tee("  COMPARISON ACROSS ROUNDS")
    tee(f"{'=' * 120}")

    strategies = ["TSMOM", "MA Crossover", "Donchian", "XS Momentum", "Carry"]

    for strat in strategies:
        tee(f"\n  --- {strat} ---")
        header = f"  {'Round':<30} {'Sharpe':>8} {'Sortino':>8} {'MaxDD':>8} {'Calmar':>8} {'R:R':>6} {'WinRate':>8} {'PF':>8} {'Return':>10}"
        tee(header)
        tee("  " + "-" * (len(header) - 2))
        for rname, results in all_rounds.items():
            if strat not in results:
                continue
            m = results[strat]["metrics"]
            tee(
                f"  {rname:<30} "
                f"{m['sharpe']:>8.3f} "
                f"{m['sortino']:>8.3f} "
                f"{m['max_dd']:>8.1%} "
                f"{m['calmar']:>8.3f} "
                f"{m['risk_reward']:>6.2f} "
                f"{m['win_rate']:>8.1%} "
                f"{m['profit_factor']:>8.2f} "
                f"{m['total_return']:>9.1%}"
            )


def save_round(round_name, results, output_text):
    round_dir = RESULTS_DIR / round_name
    (round_dir / "equity_curves").mkdir(parents=True, exist_ok=True)

    (round_dir / "summary.txt").write_text(output_text)

    rows = []
    for name, r in results.items():
        row = {"strategy": name}
        row.update(r["metrics"])
        rows.append(row)
    pd.DataFrame(rows).to_csv(round_dir / "portfolio_metrics.csv", index=False)

    for name, r in results.items():
        fname = name.lower().replace(" ", "_")
        r["equity"].to_frame("equity").to_csv(round_dir / "equity_curves" / f"{fname}.csv")

    # Append to comparison.csv
    comp_path = RESULTS_DIR / "comparison.csv"
    for name, r in results.items():
        row = {"round": round_name, "strategy": name, "timestamp": datetime.now().isoformat()}
        row.update(r["metrics"])
        comp_row = pd.DataFrame([row])
        if comp_path.exists():
            comp_row.to_csv(comp_path, mode="a", header=False, index=False)
        else:
            comp_row.to_csv(comp_path, index=False)

    # Append to experiment log
    log_path = RESULTS_DIR / "experiments.md"
    with open(log_path, "a") as f:
        f.write(f"\n## {round_name} — {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
        f.write(f"- Period: {START_DATE} to {END_DATE}\n")
        f.write(f"- Capital: ${INITIAL_CAPITAL:,.0f}\n\n")
        f.write("| Strategy | Sharpe | Sortino | MaxDD | Calmar | R:R | PF | WinRate |\n")
        f.write("|----------|--------|---------|-------|--------|-----|----|---------|\n")
        for name, r in results.items():
            m = r["metrics"]
            f.write(
                f"| {name} | {m['sharpe']:.3f} | {m['sortino']:.3f} | "
                f"{m['max_dd']:.1%} | {m['calmar']:.3f} | "
                f"{m['risk_reward']:.2f} | {m['profit_factor']:.2f} | {m['win_rate']:.1%} |\n"
            )
        f.write("\n")

    print(f"  Results saved to {round_dir}/")


# ============================================================
# Main
# ============================================================
def main():
    args = parse_args()

    print("=" * 120)
    print("  ITERATIVE STRATEGY IMPROVEMENT")
    print(f"  Period: {START_DATE} to {END_DATE} | Capital: ${INITIAL_CAPITAL:,.0f}")
    print("=" * 120)

    print("\nLoading data...")
    data = load_all_daily()
    specs = load_specs()
    closes = pd.DataFrame({sym: df["close"] for sym, df in data.items() if sym in specs})
    closes = closes.dropna(how="all")
    print(f"  {len(data)} contracts loaded\n")

    output = io.StringIO()
    all_rounds = {}

    # --------------------------------------------------------
    # Define rounds
    # --------------------------------------------------------
    rounds = {
        "R0: Baseline": {
            # No improvements
        },
        "R1: Vol-Normalization": {
            "vol_normalize": True,
            "risk_per_trade": 0.01,
        },
        "R2: Vol-Norm + Trailing Stop": {
            "vol_normalize": True,
            "risk_per_trade": 0.01,
            "trailing_stop": True,
            "atr_stop_mult": 3.0,
        },
        "R3: Vol-Norm + DD Throttle": {
            "vol_normalize": True,
            "risk_per_trade": 0.01,
            "dd_throttle": True,
            "dd_half": 0.10,
            "dd_flat": 0.20,
        },
        "R4: Vol-Norm + Stop + DD": {
            "vol_normalize": True,
            "risk_per_trade": 0.01,
            "trailing_stop": True,
            "atr_stop_mult": 3.0,
            "dd_throttle": True,
            "dd_half": 0.10,
            "dd_flat": 0.20,
        },
        "R5: Aggressive Sizing (2%)": {
            "vol_normalize": True,
            "risk_per_trade": 0.02,
            "trailing_stop": True,
            "atr_stop_mult": 2.5,
            "dd_throttle": True,
            "dd_half": 0.15,
            "dd_flat": 0.25,
        },
    }

    # Filter to specific round if requested
    if args.round:
        matching = {k: v for k, v in rounds.items() if args.round.lower() in k.lower()}
        if matching:
            rounds = matching
        else:
            print(f"Round '{args.round}' not found. Available: {list(rounds.keys())}")
            return

    # --------------------------------------------------------
    # Run each round
    # --------------------------------------------------------
    for round_name, cfg in rounds.items():
        print(f"\nRunning {round_name}...")
        results = run_round(data, specs, closes, cfg)
        all_rounds[round_name] = results
        print_round(round_name, results, output)

        if args.save:
            safe_name = round_name.lower().replace(" ", "_").replace(":", "").replace("(", "").replace(")", "").replace("%", "pct")
            save_round(safe_name, results, output.getvalue())

    # --------------------------------------------------------
    # Comparison table
    # --------------------------------------------------------
    print_comparison(all_rounds, output)

    # Save final comparison
    if args.save:
        (RESULTS_DIR / "full_comparison.txt").write_text(output.getvalue())
        print(f"\n  Full comparison saved to {RESULTS_DIR}/full_comparison.txt")


if __name__ == "__main__":
    main()
