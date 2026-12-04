from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ConstituentSpec:
    symbol: str
    weight: float
    init_price: float
    ann_vol: float
    spread_bps: float
    arrival_hz: float
    beta_mkt: float


@dataclass(frozen=True)
class BasketConfig:
    etf_symbol: str
    etf_init_price: float
    etf_spread_bps: float
    creation_fee_bps: float
    constituents: tuple[ConstituentSpec, ...]

    @property
    def symbols(self) -> list[str]:
        return [c.symbol for c in self.constituents]

    @property
    def n_assets(self) -> int:
        return len(self.constituents)

    @property
    def portfolio_weights(self) -> np.ndarray:
        return np.array([c.weight for c in self.constituents], dtype=np.float64)

    @property
    def init_prices(self) -> np.ndarray:
        return np.array([c.init_price for c in self.constituents], dtype=np.float64)

    @property
    def share_weights(self) -> np.ndarray:
        return (self.portfolio_weights * self.etf_init_price) / self.init_prices


@dataclass(frozen=True)
class FilterConfig:
    ewma_halflife_sec: float = 300.0
    shrinkage_target: str = "constant_corr"
    min_shrinkage: float = 0.05
    huber_delta: float = 2.5
    spread_noise_scale: float = 0.5
    init_cov_var: float = 1e-8
    dt_sec: float = 1.0


@dataclass(frozen=True)
class SimConfig:
    gamma: float = 1.5
    unwind_frac: float = 0.25
    max_position: int = 1
    latency_ms: float = 0.0
    creation_fee_bps: float = 0.5
    lot_size: int = 100


def load_basket_config(path: str | Path) -> BasketConfig:
    raw = json.loads(Path(path).read_text())
    etf = raw["etf"]
    constituents = tuple(ConstituentSpec(**item) for item in raw["constituents"])
    return BasketConfig(
        etf_symbol=etf["symbol"],
        etf_init_price=float(etf["initial_price"]),
        etf_spread_bps=float(etf["spread_bps"]),
        creation_fee_bps=float(etf["creation_fee_bps"]),
        constituents=constituents,
    )
