"""Turning prices into the observations the HMM sees.

Two features per day, each describing "what kind of day this was":

    log_return  -> direction and size of the move
    volatility  -> rolling std of returns (how wild it's been lately)

Both are causal: the value at day t uses only returns up to and including day t,
so the feature matrix itself never leaks the future. (The *labels* still can, if
you fit on the whole history at once — that's the whole point of walk-forward, and
what ``walkforward.py`` fixes.)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_features(prices: pd.DataFrame, vol_window: int = 20) -> pd.DataFrame:
    """Add ``log_return`` and ``volatility`` columns; drop the warm-up NaNs."""
    df = prices.copy()
    df["log_return"] = np.log(df["close"]).diff()
    df["volatility"] = df["log_return"].rolling(vol_window).std()
    return df.dropna()


FEATURE_COLS = ["log_return", "volatility"]


def standardize(train: np.ndarray, *arrays: np.ndarray):
    """Z-score features using ONLY the training rows' mean/std.

    Returns the standardized training array followed by each extra array
    transformed with the same statistics. Doing the scaling per-window (rather than
    once on the full series) is part of keeping the walk-forward honest.
    """
    mu = train.mean(axis=0)
    sigma = train.std(axis=0)
    sigma[sigma == 0] = 1.0
    out = [(train - mu) / sigma]
    out.extend((a - mu) / sigma for a in arrays)
    return out[0] if not arrays else tuple(out)
