"""Giving the HMM's anonymous states an economic meaning.

A fresh HMM fit returns states labelled 0, 1, 2... in arbitrary order — refit on a
slightly different window and "state 0" might mean something else entirely. That
label-switching would wreck a walk-forward backtest.

The fix: never trust the raw id. Each refit, we look at what each state *actually
produced* (annualized return and volatility on the training window) and map it to a
stable economic name with simple, transparent rules. The same rules every time, so
"Bullish" means the same thing across every refit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Economic regime names and the target allocation each implies.
# Transparent on purpose: stay invested in calm uptrends, step aside in storms.
ALLOCATION = {
    "Trending Up (Bullish)": 1.0,
    "Mean-Reverting / Calm": 0.6,
    "Trending Down (Bearish)": 0.0,
    "Volatile / High-Risk": 0.0,
}
DEFAULT_WEIGHT = 0.5


def describe_states(log_returns: np.ndarray, states: np.ndarray,
                    n_states: int) -> pd.DataFrame:
    """Per-state annualized return / volatility / frequency on a window."""
    rows = []
    for s in range(n_states):
        mask = states == s
        r = log_returns[mask]
        if len(r) == 0:
            rows.append({"state": s, "ann_return": 0.0, "ann_vol": 0.0,
                         "freq": 0.0})
            continue
        rows.append({
            "state": s,
            "ann_return": float(r.mean() * 252),
            "ann_vol": float(r.std() * np.sqrt(252)),
            "freq": float(mask.mean()),
        })
    return pd.DataFrame(rows).set_index("state")


def label_states(stats: pd.DataFrame) -> dict[int, str]:
    """Map raw state ids to economic names from their return/vol profile.

    The single most volatile state is always the high-risk one; the rest split on
    the sign of their drift.
    """
    labels: dict[int, str] = {}
    most_volatile = stats["ann_vol"].idxmax()
    for s, row in stats.iterrows():
        if s == most_volatile:
            labels[s] = "Volatile / High-Risk"
        elif row["ann_return"] > 0.05:
            labels[s] = "Trending Up (Bullish)"
        elif row["ann_return"] < -0.05:
            labels[s] = "Trending Down (Bearish)"
        else:
            labels[s] = "Mean-Reverting / Calm"
    return labels


def weight_for(regime: str) -> float:
    """Target portfolio weight (0..1) for a regime name."""
    return ALLOCATION.get(regime, DEFAULT_WEIGHT)
