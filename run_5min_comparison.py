#!/usr/bin/env python3
"""
Compare TSMOM strategy on 5-minute vs daily bars (same date range).

5-min adaptation:
  - Daily TSMOM uses 252-day lookback (~1 year)
  - For 5-min with ~78 bars/day over 72 days, we use equivalent
    intraday lookbacks: compute momentum over N bars where N
    corresponds to the same time horizon in days.
  - Lookbacks tested: 5d, 10d, 21d (full range too short for longer)
  - Vol-normalization applied to both timeframes for fair comparison.

Usage:
  python run_5min_comparison.py
  python run_5min_comparison.py --save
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
from src.risk import atr_position_size
from src.validation import blended_momentum_signal

DATA_DIR = Path("data/raw")
RESULTS_DIR = Path("results")
INITIAL_CAPITAL = 100_000.0

# Same date range as 5-min data
START_5M = "2026-01-09"
END_5M = "2026-03-23"

# Contracts with enough 5-min bars (exclude CT with only 151 bars)
SYMBOLS = [
    "ES", "NQ", "YM", "RTY",
    "CL", "NG", "RB", "HO",
    "GC", "SI", "HG", "PL",
    "ZB", "ZN", "ZF", "ZT",
    "ZC", "ZS", "ZW", "ZL",
    "KC", "SB", "CC",
    "EUR", "JPY", "GBP", "AUD",
]

BARS_PER_DAY = 78  # approximate for most CME futures (23h session / 5min)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--save", action="store_true")
    return p.parse_args()


def load_data(interval):
    data = {}
    for sym in SYMBOLS:
        path = DATA_DIR / f"{sym}_{interval}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        df = df.loc[START_5M:END_5M]
        if len(df) > 30:
            data[sym] = df
    return data


def compute_atr(df, period=20):
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


def atr_size(df, spec, capital, risk_pct, atr_period):
    atr = compute_atr(df, atr_period)
    dollar_vol = atr * spec.multiplier
    size = (capital * risk_pct) / dollar_vol
    return size.clip(0.01, 10.0).fillna(0.0)


def simulate_pnl(prices, positions, spec):
    pos = positions.shift(1).fillna(0)
    pos_change = pos.diff().fillna(0)
    price_change = prices.diff().fillna(0)
    gross = pos * price_change * spec.multiplier
    cost = pos_change.abs() * (spec.commission_per_side +
           spec.slippage_ticks * spec.tick_size * spec.multiplier)
    net = gross - cost
    eq = INITIAL_CAPITAL + net.cumsum()
    return eq, net


def _aggregate(all_eq, all_pnl):
    eq_df = pd.concat(all_eq, axis=1).dropna(how="all")
    pnl_df = pd.concat(all_pnl, axis=1).fillna(0)
    n = eq_df.notna().sum(axis=1).clip(lower=1)
    pnl = pnl_df.sum(axis=1) / n
    eq = INITIAL_CAPITAL + pnl.cumsum()
    return eq, pnl


# ============================================================
# TSMOM variants
# ============================================================

def tsmom_single(data, specs, lookback_bars, atr_period=20):
    """TSMOM with a single lookback (in bars)."""
    all_eq, all_pnl = [], []
    for sym, df in data.items():
        if sym not in specs or len(df) < lookback_bars + 10:
            continue
        ret = df["close"].pct_change(lookback_bars)
        sig = ret.apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
        sig[ret.isna()] = 0
        size = atr_size(df, specs[sym], INITIAL_CAPITAL, 0.01, atr_period)
        eq, pnl = simulate_pnl(df["close"], sig * size, specs[sym])
        all_eq.append(eq.rename(sym))
        all_pnl.append(pnl.rename(sym))
    if not all_eq:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    return _aggregate(all_eq, all_pnl)


def tsmom_blended(data, specs, lookback_bars_list, atr_period=20):
    """TSMOM blending multiple lookback horizons."""
    all_eq, all_pnl = [], []
    for sym, df in data.items():
        if sym not in specs or len(df) < max(lookback_bars_list) + 10:
            continue
        sig = blended_momentum_signal(df["close"], lookback_bars_list)
        size = atr_size(df, specs[sym], INITIAL_CAPITAL, 0.01, atr_period)
        eq, pnl = simulate_pnl(df["close"], sig * size, specs[sym])
        all_eq.append(eq.rename(sym))
        all_pnl.append(pnl.rename(sym))
    if not all_eq:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    return _aggregate(all_eq, all_pnl)


# ============================================================
# Per-contract breakdown
# ============================================================

def per_contract(data, specs, lookback_bars, atr_period=20):
    rows = []
    for sym, df in sorted(data.items()):
        if sym not in specs or len(df) < lookback_bars + 10:
            continue
        spec = specs[sym]
        ret = df["close"].pct_change(lookback_bars)
        sig = ret.apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
        sig[ret.isna()] = 0
        size = atr_size(df, spec, INITIAL_CAPITAL, 0.01, atr_period)
        eq, pnl = simulate_pnl(df["close"], sig * size, spec)
        m = Evaluator.compute_metrics_from_equity(eq, pnl)
        m["symbol"] = sym
        m["name"] = spec.name
        rows.append(m)
    return pd.DataFrame(rows)


# ============================================================
# Main
# ============================================================
def main():
    args = parse_args()
    output = io.StringIO()

    def tee(msg=""):
        print(msg)
        output.write(msg + "\n")

    tee("=" * 120)
    tee("  TSMOM: 5-MINUTE vs DAILY COMPARISON")
    tee(f"  Period: {START_5M} to {END_5M} (same range for both)")
    tee(f"  Capital: ${INITIAL_CAPITAL:,.0f} | Vol-normalized (ATR sizing)")
    tee("=" * 120)

    specs = load_specs()

    # Load both timeframes
    tee("\nLoading data...")
    data_5m = load_data("5m")
    data_1d = load_data("1d")
    tee(f"  5-min: {len(data_5m)} contracts, ~{np.mean([len(df) for df in data_5m.values()]):.0f} bars each")
    tee(f"  Daily: {len(data_1d)} contracts, ~{np.mean([len(df) for df in data_1d.values()]):.0f} bars each")

    # ========================================================
    # Define comparable lookbacks
    # ========================================================
    # Daily lookbacks → equivalent 5-min bar counts
    daily_lookbacks = {
        "5-day":  5,
        "10-day": 10,
        "21-day": 21,
        "42-day": 42,
    }

    fivemin_lookbacks = {
        "5-day":  5 * BARS_PER_DAY,    # 390
        "10-day": 10 * BARS_PER_DAY,   # 780
        "21-day": 21 * BARS_PER_DAY,   # 1638
        "42-day": 42 * BARS_PER_DAY,   # 3276
    }

    # ========================================================
    # PART 1: Single-lookback comparison
    # ========================================================
    tee(f"\n{'=' * 120}")
    tee("  PART 1: SINGLE-LOOKBACK TSMOM — DAILY vs 5-MIN")
    tee(f"{'=' * 120}")

    header = (
        f"  {'Lookback':<12} {'Timeframe':<10} {'Return':>10} {'Sharpe':>8} "
        f"{'Sortino':>8} {'MaxDD':>8} {'Vol':>8} {'WinRate':>8} {'PF':>8} "
        f"{'AvgWin':>10} {'AvgLoss':>10} {'R:R':>6} {'Trades':>8}"
    )
    tee(f"\n{header}")
    tee("  " + "-" * (len(header) - 2))

    results = {}
    for lb_name in ["5-day", "10-day", "21-day", "42-day"]:
        # Daily
        d_lb = daily_lookbacks[lb_name]
        eq_d, pnl_d = tsmom_single(data_1d, specs, d_lb, atr_period=min(d_lb, 14))
        if not eq_d.empty:
            m_d = Evaluator.compute_metrics_from_equity(eq_d, pnl_d)
            results[f"{lb_name}_daily"] = m_d
            tee(
                f"  {lb_name:<12} {'Daily':<10} "
                f"{m_d['total_return']:>9.2%} "
                f"{m_d['sharpe']:>8.3f} "
                f"{m_d['sortino']:>8.3f} "
                f"{m_d['max_dd']:>8.2%} "
                f"{m_d['ann_vol']:>8.2%} "
                f"{m_d['win_rate']:>8.1%} "
                f"{m_d['profit_factor']:>8.2f} "
                f"{m_d['avg_win']:>10,.2f} "
                f"{m_d['avg_loss']:>10,.2f} "
                f"{m_d['risk_reward']:>6.2f} "
                f"{m_d['num_trades']:>8}"
            )

        # 5-min
        f_lb = fivemin_lookbacks[lb_name]
        eq_f, pnl_f = tsmom_single(data_5m, specs, f_lb, atr_period=min(f_lb, 78*5))
        if not eq_f.empty:
            m_f = Evaluator.compute_metrics_from_equity(eq_f, pnl_f)
            results[f"{lb_name}_5min"] = m_f
            tee(
                f"  {'':<12} {'5-min':<10} "
                f"{m_f['total_return']:>9.2%} "
                f"{m_f['sharpe']:>8.3f} "
                f"{m_f['sortino']:>8.3f} "
                f"{m_f['max_dd']:>8.2%} "
                f"{m_f['ann_vol']:>8.2%} "
                f"{m_f['win_rate']:>8.1%} "
                f"{m_f['profit_factor']:>8.2f} "
                f"{m_f['avg_win']:>10,.2f} "
                f"{m_f['avg_loss']:>10,.2f} "
                f"{m_f['risk_reward']:>6.2f} "
                f"{m_f['num_trades']:>8}"
            )
        tee("")

    # ========================================================
    # PART 2: Blended lookback comparison
    # ========================================================
    tee(f"{'=' * 120}")
    tee("  PART 2: BLENDED TSMOM — DAILY vs 5-MIN")
    tee(f"{'=' * 120}")

    tee(f"\n{header}")
    tee("  " + "-" * (len(header) - 2))

    # Daily blended: 5, 10, 21, 42 day lookbacks
    eq_d, pnl_d = tsmom_blended(data_1d, specs, [5, 10, 21, 42], atr_period=14)
    if not eq_d.empty:
        m_d = Evaluator.compute_metrics_from_equity(eq_d, pnl_d)
        results["blended_daily"] = m_d
        tee(
            f"  {'5/10/21/42d':<12} {'Daily':<10} "
            f"{m_d['total_return']:>9.2%} "
            f"{m_d['sharpe']:>8.3f} "
            f"{m_d['sortino']:>8.3f} "
            f"{m_d['max_dd']:>8.2%} "
            f"{m_d['ann_vol']:>8.2%} "
            f"{m_d['win_rate']:>8.1%} "
            f"{m_d['profit_factor']:>8.2f} "
            f"{m_d['avg_win']:>10,.2f} "
            f"{m_d['avg_loss']:>10,.2f} "
            f"{m_d['risk_reward']:>6.2f} "
            f"{m_d['num_trades']:>8}"
        )

    # 5-min blended: equivalent bar counts
    fivemin_lbs = [5*BARS_PER_DAY, 10*BARS_PER_DAY, 21*BARS_PER_DAY, 42*BARS_PER_DAY]
    eq_f, pnl_f = tsmom_blended(data_5m, specs, fivemin_lbs, atr_period=78*5)
    if not eq_f.empty:
        m_f = Evaluator.compute_metrics_from_equity(eq_f, pnl_f)
        results["blended_5min"] = m_f
        tee(
            f"  {'5/10/21/42d':<12} {'5-min':<10} "
            f"{m_f['total_return']:>9.2%} "
            f"{m_f['sharpe']:>8.3f} "
            f"{m_f['sortino']:>8.3f} "
            f"{m_f['max_dd']:>8.2%} "
            f"{m_f['ann_vol']:>8.2%} "
            f"{m_f['win_rate']:>8.1%} "
            f"{m_f['profit_factor']:>8.2f} "
            f"{m_f['avg_win']:>10,.2f} "
            f"{m_f['avg_loss']:>10,.2f} "
            f"{m_f['risk_reward']:>6.2f} "
            f"{m_f['num_trades']:>8}"
        )

    # ========================================================
    # PART 3: Per-contract breakdown (best daily vs best 5-min)
    # ========================================================
    tee(f"\n\n{'=' * 120}")
    tee("  PART 3: PER-CONTRACT BREAKDOWN — 21-DAY LOOKBACK")
    tee(f"{'=' * 120}")

    pc_daily = per_contract(data_1d, specs, 21, atr_period=14)
    pc_5min = per_contract(data_5m, specs, 21 * BARS_PER_DAY, atr_period=78*5)

    if not pc_daily.empty and not pc_5min.empty:
        # Merge for comparison
        pc_daily = pc_daily.set_index("symbol")
        pc_5min = pc_5min.set_index("symbol")
        common = sorted(set(pc_daily.index) & set(pc_5min.index))

        tee(f"\n  {'Symbol':<6} {'Name':<22} {'Daily SR':>9} {'5min SR':>9} {'D.Ret':>8} {'5m.Ret':>8} {'D.MDD':>8} {'5m.MDD':>8} {'D.WR':>7} {'5m.WR':>7} {'D.R:R':>6} {'5m.R:R':>6}")
        tee("  " + "-" * 112)

        d_sharpes, f_sharpes = [], []
        for sym in common:
            d = pc_daily.loc[sym]
            f = pc_5min.loc[sym]
            d_sharpes.append(d["sharpe"])
            f_sharpes.append(f["sharpe"])
            tee(
                f"  {sym:<6} {d['name']:<22} "
                f"{d['sharpe']:>9.3f} {f['sharpe']:>9.3f} "
                f"{d['total_return']:>7.1%} {f['total_return']:>7.1%} "
                f"{d['max_dd']:>7.1%} {f['max_dd']:>7.1%} "
                f"{d['win_rate']:>6.1%} {f['win_rate']:>6.1%} "
                f"{d['risk_reward']:>6.2f} {f['risk_reward']:>6.2f}"
            )

        tee(f"\n  Summary:")
        tee(f"    Daily  — Avg Sharpe: {np.mean(d_sharpes):.3f}, Median: {np.median(d_sharpes):.3f}, Positive: {sum(1 for s in d_sharpes if s > 0)}/{len(d_sharpes)}")
        tee(f"    5-min  — Avg Sharpe: {np.mean(f_sharpes):.3f}, Median: {np.median(f_sharpes):.3f}, Positive: {sum(1 for s in f_sharpes if s > 0)}/{len(f_sharpes)}")
        tee(f"    Correlation of per-contract Sharpes: {np.corrcoef(d_sharpes, f_sharpes)[0,1]:.3f}")

    # ========================================================
    # PART 4: Trading statistics comparison
    # ========================================================
    tee(f"\n\n{'=' * 120}")
    tee("  PART 4: TRADING CHARACTERISTICS")
    tee(f"{'=' * 120}")

    for label, data_set, lb, atr_p in [
        ("Daily (21d)", data_1d, 21, 14),
        ("5-min (21d equiv)", data_5m, 21 * BARS_PER_DAY, 78 * 5),
    ]:
        # Count signal changes across all contracts
        total_flips = 0
        total_bars = 0
        for sym, df in data_set.items():
            if sym not in specs or len(df) < lb + 10:
                continue
            ret = df["close"].pct_change(lb)
            sig = ret.apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
            flips = (sig.diff().abs() > 0).sum()
            total_flips += flips
            total_bars += len(df)

        n_contracts = len([s for s in data_set if s in specs and len(data_set[s]) >= lb + 10])
        tee(f"\n  {label}:")
        tee(f"    Contracts:         {n_contracts}")
        tee(f"    Total bars:        {total_bars:,}")
        tee(f"    Signal flips:      {total_flips:,}")
        tee(f"    Flips/contract:    {total_flips/max(n_contracts,1):.1f}")
        tee(f"    Avg bars/trade:    {total_bars/max(total_flips,1):.0f}")

    tee(f"\n{'=' * 120}")
    tee("  DONE")
    tee(f"{'=' * 120}")

    # Save
    if args.save:
        round_dir = RESULTS_DIR / "5min_comparison"
        round_dir.mkdir(parents=True, exist_ok=True)
        (round_dir / "summary.txt").write_text(output.getvalue())
        if results:
            rows = [{"variant": k, **v} for k, v in results.items()]
            pd.DataFrame(rows).to_csv(round_dir / "metrics.csv", index=False)

        log_path = RESULTS_DIR / "experiments.md"
        with open(log_path, "a") as f:
            f.write(f"\n## 5min_comparison — {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
            f.write(f"TSMOM on 5-min vs daily bars, {START_5M} to {END_5M}\n\n")
            f.write("| Variant | Sharpe | Sortino | MaxDD | R:R | WinRate |\n")
            f.write("|---------|--------|---------|-------|-----|--------|\n")
            for k, v in results.items():
                f.write(f"| {k} | {v['sharpe']:.3f} | {v['sortino']:.3f} | {v['max_dd']:.1%} | {v['risk_reward']:.2f} | {v['win_rate']:.1%} |\n")
            f.write("\n")

        tee(f"\n  Results saved to {round_dir}/")


if __name__ == "__main__":
    main()
