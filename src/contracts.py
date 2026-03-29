from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ContractSpec:
    symbol: str
    exchange: str
    name: str
    multiplier: float
    tick_size: float
    tick_value: float
    margin_initial: float
    margin_maintenance: float
    commission_per_side: float
    slippage_ticks: int
    trading_hours: str
    roll_day: int
    months: tuple[int, ...]

    def round_to_tick(self, price: float) -> float:
        return round(round(price / self.tick_size) * self.tick_size, 10)

    def dollar_value(self, price: float, quantity: int) -> float:
        return price * self.multiplier * quantity

    def margin_required(self, quantity: int) -> float:
        return self.margin_initial * abs(quantity)

    def pnl(self, entry_price: float, exit_price: float, quantity: int) -> float:
        return (exit_price - entry_price) * self.multiplier * quantity

    def commission_round_trip(self, quantity: int) -> float:
        return self.commission_per_side * 2 * abs(quantity)

    def slippage_cost(self, quantity: int) -> float:
        return self.slippage_ticks * self.tick_value * abs(quantity)


_SPECS_CACHE: dict[str, ContractSpec] | None = None


def load_specs(yaml_path: str | Path | None = None) -> dict[str, ContractSpec]:
    global _SPECS_CACHE
    if _SPECS_CACHE is not None and yaml_path is None:
        return _SPECS_CACHE

    if yaml_path is None:
        yaml_path = Path(__file__).resolve().parent.parent / "config" / "futures_specs.yaml"
    else:
        yaml_path = Path(yaml_path)

    with open(yaml_path) as f:
        raw = yaml.safe_load(f)

    specs = {}
    for symbol, cfg in raw.items():
        specs[symbol] = ContractSpec(
            symbol=symbol,
            exchange=cfg["exchange"],
            name=cfg["name"],
            multiplier=cfg["multiplier"],
            tick_size=cfg["tick_size"],
            tick_value=cfg["tick_value"],
            margin_initial=cfg["margin_initial"],
            margin_maintenance=cfg["margin_maintenance"],
            commission_per_side=cfg["commission_per_side"],
            slippage_ticks=cfg["slippage_ticks"],
            trading_hours=cfg["trading_hours"],
            roll_day=cfg["roll_day"],
            months=tuple(cfg["months"]),
        )

    if yaml_path is None:
        _SPECS_CACHE = specs
    return specs


def get_spec(symbol: str, yaml_path: str | Path | None = None) -> ContractSpec:
    specs = load_specs(yaml_path)
    if symbol not in specs:
        raise ValueError(f"Unknown symbol: {symbol}. Available: {list(specs.keys())}")
    return specs[symbol]
