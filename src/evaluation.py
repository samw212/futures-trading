from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .engine import BacktestResult
    from .portfolio import TradeRecord


class Evaluator:
    """Computes performance metrics and generates reports."""

    @staticmethod
    def compute_metrics(result: BacktestResult) -> dict:
        eq = result.equity_curve
        if eq.empty:
            return {}

        returns = eq.pct_change().dropna()
        trades = result.trades

        # Determine annualization factor from bar frequency
        if len(eq) > 1:
            median_delta = pd.Series(eq.index).diff().median()
            seconds = median_delta.total_seconds()
            if seconds <= 60:
                bars_per_year = 252 * 6.5 * 60  # 1-min bars
            elif seconds <= 300:
                bars_per_year = 252 * 6.5 * 12  # 5-min bars
            elif seconds <= 900:
                bars_per_year = 252 * 6.5 * 4  # 15-min bars
            elif seconds <= 3600:
                bars_per_year = 252 * 6.5  # hourly
            else:
                bars_per_year = 252  # daily
        else:
            bars_per_year = 252

        metrics = {}
        metrics["total_return"] = (eq.iloc[-1] / eq.iloc[0]) - 1 if eq.iloc[0] != 0 else 0
        metrics["total_pnl"] = eq.iloc[-1] - eq.iloc[0]
        metrics["sharpe_ratio"] = Evaluator.sharpe_ratio(returns, annualization=bars_per_year)
        metrics["sortino_ratio"] = Evaluator.sortino_ratio(returns, annualization=bars_per_year)
        mdd, mdd_start, mdd_end = Evaluator.max_drawdown(eq)
        metrics["max_drawdown"] = mdd
        metrics["max_drawdown_start"] = str(mdd_start) if mdd_start else None
        metrics["max_drawdown_end"] = str(mdd_end) if mdd_end else None
        metrics["calmar_ratio"] = Evaluator.calmar_ratio(returns, eq, annualization=bars_per_year)
        metrics["volatility_ann"] = returns.std() * np.sqrt(bars_per_year) if len(returns) > 0 else 0

        # Trade metrics
        metrics["num_trades"] = len(trades)
        if trades:
            metrics["win_rate"] = Evaluator.win_rate(trades)
            metrics["profit_factor"] = Evaluator.profit_factor(trades)
            metrics["avg_trade_pnl"] = Evaluator.avg_trade_pnl(trades)
            metrics["avg_winner"] = Evaluator.avg_winner(trades)
            metrics["avg_loser"] = Evaluator.avg_loser(trades)
            metrics["avg_bars_held"] = Evaluator.avg_bars_held(trades)
            metrics["max_consecutive_losses"] = Evaluator.max_consecutive_losses(trades)
            metrics["largest_win"] = max(t.pnl for t in trades)
            metrics["largest_loss"] = min(t.pnl for t in trades)
            metrics["risk_reward"] = Evaluator.risk_reward_ratio(trades)
        else:
            for k in [
                "win_rate", "profit_factor", "avg_trade_pnl",
                "avg_winner", "avg_loser", "avg_bars_held",
                "max_consecutive_losses", "largest_win", "largest_loss",
                "risk_reward",
            ]:
                metrics[k] = 0

        return metrics

    @staticmethod
    def compute_metrics_from_equity(
        equity: pd.Series,
        daily_pnl: pd.Series,
        annualization: int = 252,
    ) -> dict:
        """Compute metrics from raw equity and PnL series (no BacktestResult needed).

        Used by vectorized backtests where there are no discrete TradeRecord objects.
        Approximates trade stats from daily PnL (winning/losing days).
        """
        if equity.empty or len(equity) < 10:
            return {k: 0 for k in [
                "total_return", "total_pnl", "sharpe", "sortino",
                "max_dd", "calmar", "ann_vol", "num_trades",
                "win_rate", "profit_factor", "avg_pnl",
                "avg_win", "avg_loss", "risk_reward",
            ]}

        returns = equity.pct_change().dropna()
        ann = annualization

        total_ret = (equity.iloc[-1] / equity.iloc[0]) - 1
        total_pnl = equity.iloc[-1] - equity.iloc[0]
        sharpe = Evaluator.sharpe_ratio(returns, annualization=ann)
        sortino = Evaluator.sortino_ratio(returns, annualization=ann)
        mdd, _, _ = Evaluator.max_drawdown(equity)
        ann_ret = returns.mean() * ann
        calmar = ann_ret / abs(mdd) if mdd != 0 else 0.0
        ann_vol = returns.std() * np.sqrt(ann) if len(returns) > 0 else 0.0

        # Trade-level approximation from daily PnL
        trading_days = daily_pnl[daily_pnl != 0]
        win_days = trading_days[trading_days > 0]
        lose_days = trading_days[trading_days < 0]

        num_trades = len(trading_days)
        win_rate = len(win_days) / num_trades if num_trades > 0 else 0
        avg_pnl = daily_pnl.mean()
        avg_win = win_days.mean() if len(win_days) > 0 else 0.0
        avg_loss = lose_days.mean() if len(lose_days) > 0 else 0.0

        gross_profit = win_days.sum() if len(win_days) > 0 else 0
        gross_loss = abs(lose_days.sum()) if len(lose_days) > 0 else 0
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else (
            float("inf") if gross_profit > 0 else 0.0
        )

        risk_reward = abs(avg_win / avg_loss) if avg_loss != 0 else 0.0

        return {
            "total_return": total_ret,
            "total_pnl": total_pnl,
            "sharpe": sharpe,
            "sortino": sortino,
            "max_dd": mdd,
            "calmar": calmar,
            "ann_vol": ann_vol,
            "num_trades": num_trades,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "avg_pnl": avg_pnl,
            "avg_win": float(avg_win),
            "avg_loss": float(avg_loss),
            "risk_reward": risk_reward,
        }

    @staticmethod
    def sharpe_ratio(
        returns: pd.Series, risk_free: float = 0.0, annualization: int = 252
    ) -> float:
        if returns.empty or returns.std() == 0:
            return 0.0
        excess = returns - risk_free / annualization
        return float(excess.mean() / excess.std() * np.sqrt(annualization))

    @staticmethod
    def sortino_ratio(
        returns: pd.Series, risk_free: float = 0.0, annualization: int = 252
    ) -> float:
        if returns.empty:
            return 0.0
        excess = returns - risk_free / annualization
        downside = excess[excess < 0]
        if downside.empty or downside.std() == 0:
            return 0.0 if excess.mean() <= 0 else float("inf")
        return float(excess.mean() / downside.std() * np.sqrt(annualization))

    @staticmethod
    def max_drawdown(
        equity: pd.Series,
    ) -> tuple[float, pd.Timestamp | None, pd.Timestamp | None]:
        if equity.empty:
            return 0.0, None, None
        peak = equity.cummax()
        drawdown = (equity - peak) / peak
        if drawdown.min() == 0:
            return 0.0, None, None
        end_idx = drawdown.idxmin()
        start_idx = equity.loc[:end_idx].idxmax()
        return float(drawdown.min()), start_idx, end_idx

    @staticmethod
    def calmar_ratio(
        returns: pd.Series, equity: pd.Series, annualization: int = 252
    ) -> float:
        ann_return = returns.mean() * annualization
        mdd, _, _ = Evaluator.max_drawdown(equity)
        if mdd == 0:
            return 0.0
        return float(ann_return / abs(mdd))

    @staticmethod
    def win_rate(trades: list[TradeRecord]) -> float:
        if not trades:
            return 0.0
        winners = sum(1 for t in trades if t.pnl > 0)
        return winners / len(trades)

    @staticmethod
    def profit_factor(trades: list[TradeRecord]) -> float:
        gross_profit = sum(t.pnl for t in trades if t.pnl > 0)
        gross_loss = abs(sum(t.pnl for t in trades if t.pnl < 0))
        if gross_loss == 0:
            return float("inf") if gross_profit > 0 else 0.0
        return gross_profit / gross_loss

    @staticmethod
    def avg_trade_pnl(trades: list[TradeRecord]) -> float:
        if not trades:
            return 0.0
        return sum(t.pnl for t in trades) / len(trades)

    @staticmethod
    def avg_winner(trades: list[TradeRecord]) -> float:
        winners = [t.pnl for t in trades if t.pnl > 0]
        return sum(winners) / len(winners) if winners else 0.0

    @staticmethod
    def avg_loser(trades: list[TradeRecord]) -> float:
        losers = [t.pnl for t in trades if t.pnl < 0]
        return sum(losers) / len(losers) if losers else 0.0

    @staticmethod
    def avg_bars_held(trades: list[TradeRecord]) -> float:
        if not trades:
            return 0.0
        return sum(t.bars_held for t in trades) / len(trades)

    @staticmethod
    def risk_reward_ratio(trades: list[TradeRecord]) -> float:
        avg_w = Evaluator.avg_winner(trades)
        avg_l = Evaluator.avg_loser(trades)
        if avg_l == 0:
            return 0.0
        return abs(avg_w / avg_l)

    @staticmethod
    def max_consecutive_losses(trades: list[TradeRecord]) -> int:
        max_streak = 0
        current = 0
        for t in trades:
            if t.pnl < 0:
                current += 1
                max_streak = max(max_streak, current)
            else:
                current = 0
        return max_streak

    @staticmethod
    def plot_results(result: BacktestResult, save_path: str | None = None) -> None:
        """4-panel performance chart."""
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates

        eq = result.equity_curve
        trades = result.trades

        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        fig.suptitle(
            f"Backtest Results — {result.config.symbol} "
            f"({result.config.start_date} to {result.config.end_date})",
            fontsize=14,
            fontweight="bold",
        )

        # --- Panel 1: Equity curve with drawdown ---
        ax1 = axes[0, 0]
        ax1.plot(eq.index, eq.values, linewidth=1.2, color="steelblue")
        peak = eq.cummax()
        ax1.fill_between(eq.index, eq.values, peak.values, alpha=0.3, color="salmon")
        ax1.set_title("Equity Curve")
        ax1.set_ylabel("Equity ($)")
        ax1.grid(True, alpha=0.3)
        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))

        # --- Panel 2: Per-trade PnL ---
        ax2 = axes[0, 1]
        if trades:
            pnls = [t.pnl for t in trades]
            colors = ["green" if p > 0 else "red" for p in pnls]
            ax2.bar(range(len(pnls)), pnls, color=colors, alpha=0.7)
            ax2.axhline(0, color="black", linewidth=0.5)
            ax2.set_title(f"Per-Trade PnL (n={len(trades)})")
            ax2.set_xlabel("Trade #")
            ax2.set_ylabel("PnL ($)")
        else:
            ax2.text(0.5, 0.5, "No trades", ha="center", va="center", transform=ax2.transAxes)
            ax2.set_title("Per-Trade PnL")
        ax2.grid(True, alpha=0.3)

        # --- Panel 3: Cumulative PnL ---
        ax3 = axes[1, 0]
        if trades:
            cum_pnl = pd.Series([t.pnl for t in trades]).cumsum()
            ax3.plot(cum_pnl.values, linewidth=1.2, color="darkgreen")
            ax3.fill_between(range(len(cum_pnl)), cum_pnl.values, alpha=0.2, color="green")
            ax3.set_title("Cumulative Trade PnL")
            ax3.set_xlabel("Trade #")
            ax3.set_ylabel("Cumulative PnL ($)")
        else:
            ax3.text(0.5, 0.5, "No trades", ha="center", va="center", transform=ax3.transAxes)
            ax3.set_title("Cumulative Trade PnL")
        ax3.grid(True, alpha=0.3)

        # --- Panel 4: Rolling Sharpe ---
        ax4 = axes[1, 1]
        returns = eq.pct_change().dropna()
        if len(returns) > 63:
            rolling_sharpe = (
                returns.rolling(63).mean() / returns.rolling(63).std()
            ) * np.sqrt(252 * 78)  # annualize for 5-min bars approx
            ax4.plot(rolling_sharpe.index, rolling_sharpe.values, linewidth=1.0, color="purple")
            ax4.axhline(0, color="black", linewidth=0.5)
            ax4.set_title("Rolling Sharpe (63-bar window)")
            ax4.set_ylabel("Sharpe Ratio")
        else:
            ax4.text(
                0.5, 0.5, "Insufficient data for rolling Sharpe",
                ha="center", va="center", transform=ax4.transAxes,
            )
            ax4.set_title("Rolling Sharpe")
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Chart saved to {save_path}")
        plt.show()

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
            f"    Risk:Reward Ratio:  {m.get('risk_reward', 0):.2f}",
            f"    Avg Bars Held:      {m.get('avg_bars_held', 0):.1f}",
            f"    Max Consec. Losses: {m.get('max_consecutive_losses', 0)}",
            "=" * 60,
        ]
        return "\n".join(lines)
