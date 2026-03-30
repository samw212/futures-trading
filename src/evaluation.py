"""Performance evaluation — metrics, reports, and plots.

Works with BacktestResult (which contains discrete TradeRecords from
the event-driven engine).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .engine import BacktestResult, TradeRecord


class Evaluator:
    """Static methods for computing metrics, printing reports, and plotting."""

    # ==================================================================
    # Core metrics
    # ==================================================================

    @staticmethod
    def compute_metrics(result: BacktestResult) -> dict:
        eq = result.equity_curve
        if eq.empty:
            return {}

        returns = eq.pct_change().dropna()
        trades = result.trades

        # Auto-detect annualisation factor from bar frequency
        bars_per_year = Evaluator._annualisation(eq)

        m: dict = {}

        # Returns
        m["total_return"] = (eq.iloc[-1] / eq.iloc[0]) - 1 if eq.iloc[0] != 0 else 0
        m["total_pnl"] = eq.iloc[-1] - eq.iloc[0]
        m["volatility_ann"] = float(returns.std() * np.sqrt(bars_per_year)) if len(returns) > 0 else 0

        # Risk-adjusted
        m["sharpe_ratio"] = Evaluator._sharpe(returns, bars_per_year)
        m["sortino_ratio"] = Evaluator._sortino(returns, bars_per_year)
        mdd, mdd_start, mdd_end = Evaluator._max_drawdown(eq)
        m["max_drawdown"] = mdd
        m["max_drawdown_start"] = str(mdd_start) if mdd_start else None
        m["max_drawdown_end"] = str(mdd_end) if mdd_end else None
        ann_return = float(returns.mean() * bars_per_year)
        m["calmar_ratio"] = ann_return / abs(mdd) if mdd != 0 else 0.0

        # Trade stats
        m["num_trades"] = len(trades)
        if trades:
            winners = [t for t in trades if t.pnl > 0]
            losers = [t for t in trades if t.pnl < 0]
            m["win_rate"] = len(winners) / len(trades)
            gross_profit = sum(t.pnl for t in winners)
            gross_loss = abs(sum(t.pnl for t in losers))
            m["profit_factor"] = gross_profit / gross_loss if gross_loss > 0 else (
                float("inf") if gross_profit > 0 else 0.0
            )
            m["avg_trade_pnl"] = sum(t.pnl for t in trades) / len(trades)
            m["avg_winner"] = sum(t.pnl for t in winners) / len(winners) if winners else 0.0
            m["avg_loser"] = sum(t.pnl for t in losers) / len(losers) if losers else 0.0
            m["largest_win"] = max(t.pnl for t in trades)
            m["largest_loss"] = min(t.pnl for t in trades)
            m["risk_reward"] = abs(m["avg_winner"] / m["avg_loser"]) if m["avg_loser"] != 0 else 0.0
            m["avg_bars_held"] = sum(t.bars_held for t in trades) / len(trades)
            m["max_consecutive_losses"] = Evaluator._max_consec_losses(trades)
        else:
            for k in [
                "win_rate", "profit_factor", "avg_trade_pnl",
                "avg_winner", "avg_loser", "largest_win", "largest_loss",
                "risk_reward", "avg_bars_held", "max_consecutive_losses",
            ]:
                m[k] = 0

        return m

    # ==================================================================
    # Report
    # ==================================================================

    @staticmethod
    def summary_report(result: BacktestResult) -> str:
        m = result.metrics
        lines = [
            "=" * 60,
            f"  BACKTEST REPORT — {result.config.symbol}",
            f"  Period: {result.config.start_date} to {result.config.end_date}",
            f"  Interval: {result.config.interval}",
            f"  Initial Capital: ${result.config.initial_capital:,.0f}",
            "=" * 60,
            "",
            "  RETURNS",
            f"    Total Return:       {m.get('total_return', 0):.2%}",
            f"    Total PnL:          ${m.get('total_pnl', 0):,.2f}",
            f"    Annualized Vol:     {m.get('volatility_ann', 0):.2%}",
            "",
            "  RISK-ADJUSTED",
            f"    Sharpe Ratio:       {m.get('sharpe_ratio', 0):.3f}",
            f"    Sortino Ratio:      {m.get('sortino_ratio', 0):.3f}",
            f"    Calmar Ratio:       {m.get('calmar_ratio', 0):.3f}",
            f"    Max Drawdown:       {m.get('max_drawdown', 0):.2%}",
            "",
            "  TRADES",
            f"    Total Trades:       {m.get('num_trades', 0)}",
            f"    Win Rate:           {m.get('win_rate', 0):.1%}",
            f"    Profit Factor:      {m.get('profit_factor', 0):.2f}",
            f"    Avg Trade PnL:      ${m.get('avg_trade_pnl', 0):,.2f}",
            f"    Avg Winner:         ${m.get('avg_winner', 0):,.2f}",
            f"    Avg Loser:          ${m.get('avg_loser', 0):,.2f}",
            f"    Largest Win:        ${m.get('largest_win', 0):,.2f}",
            f"    Largest Loss:       ${m.get('largest_loss', 0):,.2f}",
            f"    Risk:Reward:        {m.get('risk_reward', 0):.2f}",
            f"    Avg Bars Held:      {m.get('avg_bars_held', 0):.1f}",
            f"    Max Consec Losses:  {m.get('max_consecutive_losses', 0)}",
            "=" * 60,
        ]
        return "\n".join(lines)

    # ==================================================================
    # Plot
    # ==================================================================

    @staticmethod
    def plot_results(result: BacktestResult, save_path: str | None = None) -> None:
        """4-panel performance chart."""
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates

        eq = result.equity_curve
        trades = result.trades

        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        fig.suptitle(
            f"Backtest — {result.config.symbol}  "
            f"({result.config.start_date} to {result.config.end_date})",
            fontsize=14, fontweight="bold",
        )

        # Panel 1: Equity curve with drawdown
        ax = axes[0, 0]
        ax.plot(eq.index, eq.values, linewidth=1.2, color="steelblue")
        peak = eq.cummax()
        ax.fill_between(eq.index, eq.values, peak.values, alpha=0.3, color="salmon")
        ax.set_title("Equity Curve")
        ax.set_ylabel("Equity ($)")
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))

        # Panel 2: Per-trade PnL
        ax = axes[0, 1]
        if trades:
            pnls = [t.pnl for t in trades]
            colors = ["green" if p > 0 else "red" for p in pnls]
            ax.bar(range(len(pnls)), pnls, color=colors, alpha=0.7)
            ax.axhline(0, color="black", linewidth=0.5)
            ax.set_title(f"Per-Trade PnL (n={len(trades)})")
            ax.set_xlabel("Trade #")
            ax.set_ylabel("PnL ($)")
        else:
            ax.text(0.5, 0.5, "No trades", ha="center", va="center", transform=ax.transAxes)
            ax.set_title("Per-Trade PnL")
        ax.grid(True, alpha=0.3)

        # Panel 3: Cumulative PnL
        ax = axes[1, 0]
        if trades:
            cum_pnl = pd.Series([t.pnl for t in trades]).cumsum()
            ax.plot(cum_pnl.values, linewidth=1.2, color="darkgreen")
            ax.fill_between(range(len(cum_pnl)), cum_pnl.values, alpha=0.2, color="green")
            ax.set_title("Cumulative Trade PnL")
            ax.set_xlabel("Trade #")
            ax.set_ylabel("Cumulative PnL ($)")
        else:
            ax.text(0.5, 0.5, "No trades", ha="center", va="center", transform=ax.transAxes)
            ax.set_title("Cumulative Trade PnL")
        ax.grid(True, alpha=0.3)

        # Panel 4: Rolling Sharpe
        ax = axes[1, 1]
        rets = eq.pct_change().dropna()
        window = min(63, len(rets) // 3) if len(rets) > 10 else len(rets)
        if window > 1:
            bars_per_year = Evaluator._annualisation(eq)
            rolling_sr = (
                rets.rolling(window).mean() / rets.rolling(window).std()
            ) * np.sqrt(bars_per_year)
            ax.plot(rolling_sr.index, rolling_sr.values, linewidth=1.0, color="purple")
            ax.axhline(0, color="black", linewidth=0.5)
            ax.set_title(f"Rolling Sharpe ({window}-bar)")
            ax.set_ylabel("Sharpe Ratio")
        else:
            ax.text(0.5, 0.5, "Insufficient data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title("Rolling Sharpe")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Chart saved to {save_path}")
        plt.show()

    # ==================================================================
    # Private helpers
    # ==================================================================

    @staticmethod
    def _annualisation(eq: pd.Series) -> float:
        if len(eq) < 2:
            return 252
        median_delta = pd.Series(eq.index).diff().median()
        secs = median_delta.total_seconds()
        if secs <= 60:
            return 252 * 6.5 * 60
        if secs <= 300:
            return 252 * 6.5 * 12
        if secs <= 900:
            return 252 * 6.5 * 4
        if secs <= 3600:
            return 252 * 6.5
        return 252

    @staticmethod
    def _sharpe(returns: pd.Series, ann: float) -> float:
        if returns.empty or returns.std() == 0:
            return 0.0
        return float(returns.mean() / returns.std() * np.sqrt(ann))

    @staticmethod
    def _sortino(returns: pd.Series, ann: float) -> float:
        if returns.empty:
            return 0.0
        downside = returns[returns < 0]
        if downside.empty or downside.std() == 0:
            return 0.0 if returns.mean() <= 0 else float("inf")
        return float(returns.mean() / downside.std() * np.sqrt(ann))

    @staticmethod
    def _max_drawdown(eq: pd.Series) -> tuple[float, pd.Timestamp | None, pd.Timestamp | None]:
        if eq.empty:
            return 0.0, None, None
        peak = eq.cummax()
        dd = (eq - peak) / peak
        if dd.min() == 0:
            return 0.0, None, None
        end_idx = dd.idxmin()
        start_idx = eq.loc[:end_idx].idxmax()
        return float(dd.min()), start_idx, end_idx

    @staticmethod
    def _max_consec_losses(trades: list[TradeRecord]) -> int:
        max_streak = current = 0
        for t in trades:
            if t.pnl < 0:
                current += 1
                max_streak = max(max_streak, current)
            else:
                current = 0
        return max_streak
