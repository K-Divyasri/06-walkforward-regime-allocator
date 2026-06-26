"""Where the price series comes from.

Two sources, same shape out: a DataFrame indexed by date with a single lowercase
``close`` column.

  - ``demo_prices``  builds a synthetic series that deliberately walks through
                     calm-bull / choppy / crisis stretches, so the model has real
                     structure to find. The app always works with this, offline.
  - ``load_prices``  pulls daily closes from Yahoo Finance via yfinance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def demo_prices(seed: int = 7) -> pd.DataFrame:
    """A synthetic close series that cycles through three hidden regimes.

    Each regime has its own (drift, volatility); the crisis stretches are short
    and sharp, the way real drawdowns tend to be.
    """
    rng = np.random.default_rng(seed)

    regimes = {
        "calm_bull": (0.0010, 0.008),
        "choppy":    (0.0002, 0.013),
        "crisis":    (-0.0016, 0.028),
    }
    plan = [
        ("calm_bull", 480),
        ("choppy", 160),
        ("crisis", 70),
        ("calm_bull", 520),
        ("choppy", 140),
        ("crisis", 60),
        ("calm_bull", 300),
    ]

    rets = np.concatenate(
        [rng.normal(*regimes[name], size=length) for name, length in plan])
    price = 100.0 * np.exp(np.cumsum(rets))
    dates = pd.bdate_range(end=pd.Timestamp("2025-12-31"), periods=len(price))
    df = pd.DataFrame({"close": price}, index=dates)
    df.index.name = "date"
    return df


def load_prices(ticker: str, period: str = "10y",
                interval: str = "1d") -> pd.DataFrame:
    """Download a daily close series from Yahoo Finance.

    Imported lazily so demo mode never needs the network.
    """
    import yfinance as yf

    raw = yf.download(ticker, period=period, interval=interval,
                      auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise ValueError(f"No data returned for '{ticker}'. Check the symbol.")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw = raw.rename(columns=str.lower)
    df = raw[["close"]].dropna()
    df.index.name = "date"
    return df
