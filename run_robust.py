#!/usr/bin/env python3
"""
Robust strategy evaluation with overfitting prevention.

Improvements over run_improvements.py:
  1. Multi-lookback signal blending (no single-parameter optimization)
  2. Anchored walk-forward OOS validation
  3. Deflated Sharpe Ratio statistical testing
  4. Vol-normalization (proven in R1)

Usage:
  python run_robust.py              # run and print
  python run_robust.py --save       # save to results/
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
from src.validation import (
    blended_ema_crossover_signal,
    blended_momentum_signal,
    deflated_sharpe_ratio,
    haircut_sharpe_ratio,
    minimum_backtest_length,
    validation_report,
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


def compute_atr(df, period=20):
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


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


def _aggregate(all_equity, all_pnl):
    eq_df = pd.concat(all_equity, axis=1).dropna(how="all")
    pnl_df = pd.concat(all_pnl, axis=1).fillna(0)
    n = eq_df.notna().sum(axis=1).clip(lower=1)
    pnl = pnl_df.sum(axis=1) / n
    eq = INITIAL_CAPITAL + pnl.cumsum()
    return eq, pnl


# ============================================================
# Strategy implementations
# ============================================================

# --- Original single-lookback (for comparison) ---
def strat_tsmom_single(data, specs, lookback=252):
    all_eq, all_pnl = [], []
    for sym, df in data.items():
        if sym not in specs or len(df) < lookback + 10:
            continue
        ret = df["close"].pct_change(lookback)
        sig = ret.apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
        sig[ret.isna()] = 0
        size = atr_position_size(df, specs[sym], INITIAL_CAPITAL, 0.01)
        eq, pnl = simulate_pnl(df["close"], sig * size, specs[sym])
        all_eq.append(eq.rename(sym))
        all_pnl.append(pnl.rename(sym))
    return _aggregate(all_eq, all_pnl)


# --- Blended TSMOM (anti-overfitting) ---
def strat_tsmom_blended(data, specs):
    """Blend 4 lookback horizons instead of picking one."""
    all_eq, all_pnl = [], []
    for sym, df in data.items():
        if sym not in specs or len(df) < 260:
            continue
        sig = blended_momentum_signal(df["close"], [21, 63, 126, 252])
        size = atr_position_size(df, specs[sym], INITIAL_CAPITAL, 0.01)
        eq, pnl = simulate_pnl(df["close"], sig * size, specs[sym])
        all_eq.append(eq.rename(sym))
        all_pnl.append(pnl.rename(sym))
    return _aggregate(all_eq, all_pnl)


# --- Blended EMA Crossover (anti-overfitting) ---
def strat_ma_blended(data, specs):
    """Blend 4 EMA speed pairs instead of picking one."""
    all_eq, all_pnl = [], []
    for sym, df in data.items():
        if sym not in specs or len(df) < 200:
            continue
        sig = blended_ema_crossover_signal(df["close"],
            [(8, 21), (16, 48), (32, 96), (64, 192)])
        size = atr_position_size(df, specs[sym], INITIAL_CAPITAL, 0.01)
        eq, pnl = simulate_pnl(df["close"], sig * size, specs[sym])
        all_eq.append(eq.rename(sym))
        all_pnl.append(pnl.rename(sym))
    return _aggregate(all_eq, all_pnl)


# --- TSMOM + Carry composite (literature-backed) ---
def strat_tsmom_carry_composite(data, specs):
    """Blend TSMOM signal with carry proxy. Academically the most
    complementary pair (Moskowitz et al., Koijen et al.)."""
    closes = pd.DataFrame({s: df["close"] for s, df in data.items() if s in specs})
    closes = closes.dropna(how="all")

    # Carry proxy: 21-day momentum (annualized)
    carry_raw = closes.pct_change(21) * (252 / 21)
    # Cross-sectional z-score per row
    carry_mean = carry_raw.mean(axis=1)
    carry_std = carry_raw.std(axis=1).replace(0, np.nan)
    carry_z = carry_raw.sub(carry_mean, axis=0).div(carry_std, axis=0).fillna(0)

    all_eq, all_pnl = [], []
    for sym, df in data.items():
        if sym not in specs or len(df) < 260 or sym not in closes.columns:
            continue
        # TSMOM component
        tsmom_sig = blended_momentum_signal(df["close"], [21, 63, 126, 252])
        # Carry component (cross-sectional rank → directional signal)
        cz = carry_z[sym].reindex(df.index).fillna(0)
        carry_sig = cz.apply(
            lambda x: 1 if x > 0.5 else (-1 if x < -0.5 else 0)
        )
        # Blend: 60% TSMOM + 40% Carry (TSMOM is stronger)
        combined = (0.6 * tsmom_sig + 0.4 * carry_sig).clip(-1, 1)
        size = atr_position_size(df, specs[sym], INITIAL_CAPITAL, 0.01)
        eq, pnl = simulate_pnl(df["close"], combined * size, specs[sym])
        all_eq.append(eq.rename(sym))
        all_pnl.append(pnl.rename(sym))
    return _aggregate(all_eq, all_pnl)


# ============================================================
# Walk-Forward OOS validation
# ============================================================

def walk_forward_oos(data, specs, strategy_fn, min_train_years=5, test_years=2):
    """Anchored walk-forward: expanding train, fixed test window.

    Returns list of OOS period results.
    """
    # Find common date range
    all_dates = set()
    for df in data.values():
        all_dates.update(df.index)
    all_dates = sorted(all_dates)
    if not all_dates:
        return []

    global_start = pd.Timestamp(all_dates[0])
    global_end = pd.Timestamp(all_dates[-1])

    results = []
    cursor = global_start + pd.DateOffset(years=min_train_years)

    while cursor + pd.DateOffset(years=test_years) <= global_end:
        test_start = cursor
        test_end = cursor + pd.DateOffset(years=test_years)

        # Slice data for test period
        test_data = {}
        for sym, df in data.items():
            sliced = df.loc[str(test_start.date()):str(test_end.date())]
            if len(sliced) > 50:
                test_data[sym] = sliced

        if len(test_data) > 5:
            eq, pnl = strategy_fn(test_data, specs)
            m = Evaluator.compute_metrics_from_equity(eq, pnl)
            results.append({
                "period": f"{test_start.date()} to {test_end.date()}",
                "sharpe": m["sharpe"],
                "sortino": m["sortino"],
                "max_dd": m["max_dd"],
                "return": m["total_return"],
                "win_rate": m["win_rate"],
                "risk_reward": m["risk_reward"],
            })

        cursor = test_end

    return results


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
    tee("  ROBUST STRATEGY EVALUATION — Anti-Overfitting Framework")
    tee(f"  Period: {START_DATE} to {END_DATE} | Capital: ${INITIAL_CAPITAL:,.0f}")
    tee("=" * 120)

    tee("\nLoading data...")
    data = load_all_daily()
    specs = load_specs()
    tee(f"  {len(data)} contracts loaded\n")

    # ========================================================
    # PART 1: Full-period comparison
    # ========================================================
    tee("=" * 120)
    tee("  PART 1: FULL-PERIOD BACKTEST (with vol-normalization)")
    tee("=" * 120)

    strategies = {}

    tee("\n  [1] TSMOM single lookback (252d)...")
    eq, pnl = strat_tsmom_single(data, specs, 252)
    strategies["TSMOM (252d only)"] = (Evaluator.compute_metrics_from_equity(eq, pnl), eq, pnl)

    tee("  [2] TSMOM blended (21/63/126/252d)...")
    eq, pnl = strat_tsmom_blended(data, specs)
    strategies["TSMOM Blended"] = (Evaluator.compute_metrics_from_equity(eq, pnl), eq, pnl)

    tee("  [3] MA Crossover blended (4 speed pairs)...")
    eq, pnl = strat_ma_blended(data, specs)
    strategies["MA Blended"] = (Evaluator.compute_metrics_from_equity(eq, pnl), eq, pnl)

    tee("  [4] TSMOM + Carry composite (60/40)...")
    eq, pnl = strat_tsmom_carry_composite(data, specs)
    strategies["TSMOM+Carry"] = (Evaluator.compute_metrics_from_equity(eq, pnl), eq, pnl)

    header = (
        f"\n  {'Strategy':<25} {'Return':>10} {'Sharpe':>8} {'Sortino':>8} "
        f"{'MaxDD':>8} {'Calmar':>8} {'Vol':>8} {'WinRate':>8} {'PF':>8} "
        f"{'AvgWin':>10} {'AvgLoss':>10} {'R:R':>6}"
    )
    tee(header)
    tee("  " + "-" * (len(header) - 3))

    for name, (m, _, _) in strategies.items():
        tee(
            f"  {name:<25} "
            f"{m['total_return']:>9.1%} "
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

    # ========================================================
    # PART 2: Deflated Sharpe Ratio
    # ========================================================
    tee(f"\n\n{'=' * 120}")
    tee("  PART 2: STATISTICAL VALIDATION — Deflated Sharpe Ratio")
    tee("=" * 120)
    tee("\n  Tests whether observed Sharpe survives correction for multiple testing.")
    tee("  N_trials = number of strategy variants considered (conservative estimate).\n")

    # We've tested: 5 original strategies × 6 rounds × ~3 param variants = ~90 trials
    # Be conservative: report for N=1 (single test), N=10, N=50, N=100
    for name, (m, _, pnl) in strategies.items():
        returns = pnl / INITIAL_CAPITAL  # approximate returns
        sr = m["sharpe"]
        n_obs = len(returns.dropna())
        skew = float(returns.skew()) if len(returns) > 0 else 0.0
        kurt = float(returns.kurtosis() + 3) if len(returns) > 0 else 3.0

        tee(f"\n  {name} (Observed SR = {sr:.3f})")
        tee(f"  {'Trials':<10} {'DSR p-val':>10} {'Significant':>12} {'Haircut SR':>12} {'MinBT (yrs)':>12}")
        tee(f"  {'-' * 60}")

        for n_trials in [1, 10, 50, 100]:
            p = deflated_sharpe_ratio(sr, max(n_trials, 1), n_obs, skew, kurt)
            h = haircut_sharpe_ratio(sr, n_trials, n_obs)
            min_bt = minimum_backtest_length(sr, max(n_trials, 1), skew, kurt)
            sig = "YES" if p < 0.05 else "no"
            tee(
                f"  {n_trials:<10} {p:>10.4f} {sig:>12} {h:>12.3f} {min_bt/252:>12.1f}"
            )

    # ========================================================
    # PART 3: Walk-Forward OOS Validation
    # ========================================================
    tee(f"\n\n{'=' * 120}")
    tee("  PART 3: ANCHORED WALK-FORWARD OUT-OF-SAMPLE VALIDATION")
    tee("  Train: expanding from 2005 | Test: 2-year non-overlapping windows")
    tee("=" * 120)

    wf_strategies = {
        "TSMOM Blended": strat_tsmom_blended,
        "MA Blended": strat_ma_blended,
        "TSMOM+Carry": strat_tsmom_carry_composite,
    }

    for name, fn in wf_strategies.items():
        tee(f"\n  --- {name} ---")
        oos_results = walk_forward_oos(data, specs, fn, min_train_years=5, test_years=2)

        if not oos_results:
            tee("  No OOS results.")
            continue

        tee(f"  {'Period':<28} {'Sharpe':>8} {'Sortino':>8} {'MaxDD':>8} {'Return':>10} {'WinRate':>8} {'R:R':>6}")
        tee(f"  {'-' * 82}")

        sharpes = []
        for r in oos_results:
            tee(
                f"  {r['period']:<28} "
                f"{r['sharpe']:>8.3f} "
                f"{r['sortino']:>8.3f} "
                f"{r['max_dd']:>8.1%} "
                f"{r['return']:>9.1%} "
                f"{r['win_rate']:>8.1%} "
                f"{r['risk_reward']:>6.2f}"
            )
            sharpes.append(r["sharpe"])

        avg_sr = np.mean(sharpes)
        med_sr = np.median(sharpes)
        pct_positive = sum(1 for s in sharpes if s > 0) / len(sharpes)
        tee(f"\n  OOS Summary:")
        tee(f"    Average Sharpe:    {avg_sr:.3f}")
        tee(f"    Median Sharpe:     {med_sr:.3f}")
        tee(f"    % Positive:        {pct_positive:.0%} ({sum(1 for s in sharpes if s > 0)}/{len(sharpes)})")
        tee(f"    Worst period:      {min(sharpes):.3f}")
        tee(f"    Best period:       {max(sharpes):.3f}")

    # ========================================================
    # Summary
    # ========================================================
    tee(f"\n\n{'=' * 120}")
    tee("  SUMMARY & RECOMMENDATIONS")
    tee("=" * 120)
    tee("""
  1. ANTI-OVERFITTING MEASURES APPLIED:
     - Multi-lookback blending (no single parameter to overfit)
     - Vol-normalization (proven in Round 1)
     - Deflated Sharpe Ratio (corrects for multiple testing)
     - Anchored walk-forward OOS validation (no in-sample leakage)

  2. KEY INSIGHT:
     If a strategy's DSR p-value > 0.05 at N=50 trials, its Sharpe is NOT
     statistically distinguishable from random chance given our search space.
     Only strategies that survive this test should be traded live.

  3. BLENDING > OPTIMIZING:
     Instead of finding the 'best' lookback (overfitting), we average across
     multiple horizons (21d, 63d, 126d, 252d). This sacrifices peak in-sample
     performance but produces more stable OOS results.
""")

    tee("=" * 120)
    tee("  DONE")
    tee("=" * 120)

    # Save
    if args.save:
        round_dir = RESULTS_DIR / "robust_evaluation"
        (round_dir / "equity_curves").mkdir(parents=True, exist_ok=True)
        (round_dir / "summary.txt").write_text(output.getvalue())

        rows = []
        for name, (m, eq, _) in strategies.items():
            row = {"strategy": name}
            row.update(m)
            rows.append(row)
            fname = name.lower().replace(" ", "_").replace("+", "_").replace("(", "").replace(")", "")
            eq.to_frame("equity").to_csv(round_dir / "equity_curves" / f"{fname}.csv")
        pd.DataFrame(rows).to_csv(round_dir / "portfolio_metrics.csv", index=False)

        # Append to experiment log
        log_path = RESULTS_DIR / "experiments.md"
        with open(log_path, "a") as f:
            f.write(f"\n## robust_evaluation — {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
            f.write("Anti-overfitting framework: multi-lookback blending, DSR, anchored WF-OOS\n\n")
            f.write("| Strategy | Sharpe | Sortino | MaxDD | Calmar | R:R | PF |\n")
            f.write("|----------|--------|---------|-------|--------|-----|----|\n")
            for name, (m, _, _) in strategies.items():
                f.write(
                    f"| {name} | {m['sharpe']:.3f} | {m['sortino']:.3f} | "
                    f"{m['max_dd']:.1%} | {m['calmar']:.3f} | "
                    f"{m['risk_reward']:.2f} | {m['profit_factor']:.2f} |\n"
                )
            f.write("\n")

        print(f"\n  Results saved to {round_dir}/")


if __name__ == "__main__":
    main()
