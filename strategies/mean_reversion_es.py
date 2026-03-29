from __future__ import annotations

import pandas as pd

from src.contracts import ContractSpec
from src.factors import ATR, VWAP, ZScore, Factor
from src.orders import Order, OrderSide, OrderType
from src.strategy import Strategy


class MeanReversionES(Strategy):
    """Intraday mean-reversion on ES using VWAP z-score.

    Logic:
      - Long when z-score < -entry_threshold (price far below VWAP)
      - Short when z-score > +entry_threshold (price far above VWAP)
      - Exit when z-score crosses back through exit_threshold toward 0
      - Max 1 contract position

    Tunable parameters:
      - zscore_period (default: 20)
      - entry_threshold (default: 2.0)
      - exit_threshold (default: 0.3)
    """

    @property
    def name(self) -> str:
        return "mean_reversion_es"

    def get_factors(self) -> list[Factor]:
        return [
            VWAP(),
            ZScore(period=self.params.get("zscore_period", 20)),
            ATR(period=14),
        ]

    def on_bar(
        self,
        timestamp: pd.Timestamp,
        bar: pd.Series,
        factors: pd.Series,
    ) -> list[Order]:
        zscore_col = f"zscore_{self.params.get('zscore_period', 20)}"

        if zscore_col not in factors.index or pd.isna(factors[zscore_col]):
            return []

        zscore = factors[zscore_col]
        pos = self.portfolio.current_position
        threshold = self.params.get("entry_threshold", 2.0)
        exit_thresh = self.params.get("exit_threshold", 0.3)
        orders = []

        # Entry
        if pos == 0:
            if zscore < -threshold:
                orders.append(
                    Order(
                        timestamp=timestamp,
                        symbol=self.symbol,
                        side=OrderSide.BUY,
                        order_type=OrderType.MARKET,
                        quantity=1,
                    )
                )
            elif zscore > threshold:
                orders.append(
                    Order(
                        timestamp=timestamp,
                        symbol=self.symbol,
                        side=OrderSide.SELL,
                        order_type=OrderType.MARKET,
                        quantity=1,
                    )
                )

        # Exit
        elif pos > 0 and zscore > -exit_thresh:
            orders.append(
                Order(
                    timestamp=timestamp,
                    symbol=self.symbol,
                    side=OrderSide.SELL,
                    order_type=OrderType.MARKET,
                    quantity=1,
                )
            )
        elif pos < 0 and zscore < exit_thresh:
            orders.append(
                Order(
                    timestamp=timestamp,
                    symbol=self.symbol,
                    side=OrderSide.BUY,
                    order_type=OrderType.MARKET,
                    quantity=1,
                )
            )

        return orders
