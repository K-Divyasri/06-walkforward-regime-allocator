"""From regime calls to equity curves and the numbers that matter.

The allocation for a day is decided from that day's regime, then applied to the
*next* day's return (``weight.shift(1)``) so we never trade on information we
wouldn't have had yet. We build three curves:

    honest    -> walk-forward allocation (the deployable one)
    cheat     -> full-history allocation (lookahead; here only to expose it)
    buy & hold-> always fully invested

The gap between the honest and cheat curves is the lookahead inflation — the single
most useful thing this project shows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_curves(daily: pd.DataFrame) -> pd.DataFrame:
    """Add strategy log-returns and equity curves to the daily table."""
    df = daily.copy()
    r = df["log_return"]

    df["honest_logret"] = df["weight"].shift(1).fillna(0.0) * r
    df["cheat_logret"] = df["cheat_weight"].shift(1).fillna(0.0) * r
    df["bh_logret"] = r

    for name in ["honest", "cheat", "bh"]:
        df[f"{name}_equity"] = np.exp(df[f"{name}_logret"].cumsum())
    return df


def performance(log_returns: pd.Series, periods: int = 252) -> dict[str, float]:
    """Headline metrics from a series of daily LOG returns."""
    r = log_returns.dropna()
    if len(r) == 0 or r.std() == 0:
        return {"total_return": 0.0, "ann_return": 0.0, "ann_vol": 0.0,
                "sharpe": 0.0, "max_drawdown": 0.0}

    total = float(np.exp(r.sum()) - 1)
    ann_ret = float(r.mean() * periods)
    ann_vol = float(r.std() * np.sqrt(periods))
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0

    equity = np.exp(r.cumsum())
    max_dd = float((equity / equity.cummax() - 1).min())

    return {"total_return": total, "ann_return": ann_ret, "ann_vol": ann_vol,
            "sharpe": float(sharpe), "max_drawdown": max_dd}


def turnover(weights: pd.Series) -> float:
    """Average daily change in allocation — a proxy for trading cost exposure."""
    return float(weights.diff().abs().mean())


def regime_stability(regimes: pd.Series) -> float:
    """Average regime duration in days (higher = fewer whipsaw switches)."""
    if len(regimes) == 0:
        return 0.0
    switches = int((regimes.values[1:] != regimes.values[:-1]).sum())
    return float(len(regimes) / (switches + 1))


def summary_table(curves: pd.DataFrame) -> pd.DataFrame:
    """One row per strategy: the metrics, side by side."""
    rows = {}
    for name, col in [("Walk-forward (honest)", "honest_logret"),
                      ("Full-history (lookahead)", "cheat_logret"),
                      ("Buy & Hold", "bh_logret")]:
        m = performance(curves[col])
        rows[name] = {
            "Total Return": m["total_return"],
            "Ann. Return": m["ann_return"],
            "Ann. Vol": m["ann_vol"],
            "Sharpe": m["sharpe"],
            "Max Drawdown": m["max_drawdown"],
        }
    out = pd.DataFrame(rows).T
    out["Turnover"] = [turnover(curves["weight"]),
                       turnover(curves["cheat_weight"]), 0.0]
    return out
