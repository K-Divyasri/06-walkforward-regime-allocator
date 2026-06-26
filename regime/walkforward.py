"""The honest engine — and the cheating one, on purpose, side by side.

The original `regime-detector` fit its HMM on the *entire* history and then
backtested on that same history. The model had therefore "seen" every crash before
it labelled the days leading up to it, which quietly flatters the results. That's
lookahead bias.

This module runs two things over the same series:

  1. HONEST walk-forward. Walk day by day. Refit the HMM only on data up to today,
     classify today's regime with the *forward* filter (no future), set tomorrow's
     allocation. Between refits, advance the belief one day at a time with the
     online forward update (cheap, deployable).

  2. CHEATING full-history. Fit one HMM on everything, Viterbi-decode the whole
     series at once, allocate. This is the old approach, kept so we can *measure*
     exactly how much the lookahead inflated the backtest.

A Random-Forest regime classifier rides along as a second opinion: each refit it
learns the HMM's current labels and predicts today's regime, giving an
HMM-vs-RF agreement panel.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from .features import FEATURE_COLS, standardize
from .hmm import GaussianHMM
from .model import describe_states, label_states, weight_for


def _fit_window(X_raw: np.ndarray, n_states: int, seed: int):
    """Fit HMM + scaler + economic label map + RF on one training window.

    Returns (hmm, mu, sigma, label_map, rf, last_log_alpha) where ``last_log_alpha``
    is the online forward message at the final training day.
    """
    Xs, mu, sigma = _standardize_fit(X_raw)
    hmm = GaussianHMM(n_states=n_states, seed=seed).fit(Xs)

    states = hmm.predict(Xs)                       # Viterbi, for labelling only
    stats = describe_states(X_raw[:, 0], states, n_states)  # col 0 = log_return
    label_map = label_states(stats)

    # n_jobs=1 on purpose: we predict one row per day, so spawning workers would
    # only add overhead (and noisy joblib warnings).
    rf = RandomForestClassifier(n_estimators=120, max_depth=6,
                                random_state=seed, n_jobs=1)
    y = np.array([label_map[s] for s in states])
    rf.fit(Xs, y)

    # Replay the forward message across the window so the incremental loop can
    # pick up exactly where the fit left off.
    log_a = hmm.forward_init(Xs[0])
    for i in range(1, len(Xs)):
        log_a = hmm.forward_step(log_a, Xs[i])
    return hmm, mu, sigma, label_map, rf, log_a


def _standardize_fit(X_raw: np.ndarray):
    mu = X_raw.mean(axis=0)
    sigma = X_raw.std(axis=0)
    sigma[sigma == 0] = 1.0
    return (X_raw - mu) / sigma, mu, sigma


def run_walkforward(features: pd.DataFrame, n_states: int = 3,
                    train_frac: float = 0.5, refit_every: int = 21,
                    seed: int = 42) -> dict:
    """Run the honest walk-forward and the cheating full-history baseline.

    Returns a dict with:
      daily        : per-day DataFrame (regime, weight, cheat_regime, ... ) over
                     the out-of-sample period.
      transitions  : regime-to-regime transition-count matrix (honest path).
      state_stats  : per-state return/vol/freq from the final refit.
      agreement    : fraction of days the HMM and RF agree.
      n_refits     : how many full refits the honest run did.
    """
    X_raw = features[FEATURE_COLS].to_numpy(dtype=float)
    log_ret = features["log_return"].to_numpy(dtype=float)
    n = len(features)
    start = max(int(n * train_frac), 60)
    if start >= n - 5:
        raise ValueError("Not enough data for a walk-forward (need a longer series).")

    honest_regime: list[str] = []
    honest_conf: list[float] = []
    rf_regime: list[str] = []

    hmm = mu = sigma = label_map = rf = log_a = None
    last_stats = None

    for j, t in enumerate(range(start, n)):
        if j % refit_every == 0:
            # Refit on everything up to and including today (no future).
            hmm, mu, sigma, label_map, rf, log_a = _fit_window(
                X_raw[: t + 1], n_states, seed)
            states = hmm.predict((X_raw[: t + 1] - mu) / sigma)
            last_stats = describe_states(X_raw[: t + 1, 0], states, n_states)
        else:
            # Cheap path: advance the frozen model's belief by one day.
            x_row = (X_raw[t] - mu) / sigma
            log_a = hmm.forward_step(log_a, x_row)

        belief = GaussianHMM.belief(log_a)
        state_today = int(np.argmax(belief))
        honest_regime.append(label_map[state_today])
        honest_conf.append(float(belief[state_today]))

        x_row = (X_raw[t] - mu) / sigma
        rf_regime.append(str(rf.predict(x_row[None, :])[0]))

    # ---- the cheating full-history baseline ------------------------------ #
    Xs_all, _, _ = _standardize_fit(X_raw)
    cheat_hmm = GaussianHMM(n_states=n_states, seed=seed).fit(Xs_all)
    cheat_states = cheat_hmm.predict(Xs_all)
    cheat_stats = describe_states(X_raw[:, 0], cheat_states, n_states)
    cheat_labels = label_states(cheat_stats)
    cheat_regime_full = np.array([cheat_labels[s] for s in cheat_states])

    # ---- assemble the out-of-sample daily table -------------------------- #
    idx = features.index[start:]
    daily = pd.DataFrame({
        "close": features["close"].to_numpy()[start:],
        "log_return": log_ret[start:],
        "regime": honest_regime,
        "confidence": honest_conf,
        "rf_regime": rf_regime,
        "cheat_regime": cheat_regime_full[start:],
    }, index=idx)
    daily["weight"] = daily["regime"].map(weight_for)
    daily["cheat_weight"] = daily["cheat_regime"].map(weight_for)

    transitions = _transition_matrix(daily["regime"])
    agreement = float((daily["regime"] == daily["rf_regime"]).mean())
    n_refits = int(np.ceil((n - start) / refit_every))

    return {
        "daily": daily,
        "transitions": transitions,
        "state_stats": last_stats,
        "agreement": agreement,
        "n_refits": n_refits,
    }


def _transition_matrix(regimes: pd.Series) -> pd.DataFrame:
    """Count regime[t] -> regime[t+1] transitions, row-normalized to probabilities."""
    names = list(dict.fromkeys(regimes))  # preserve first-seen order
    mat = pd.DataFrame(0.0, index=names, columns=names)
    prev = regimes.iloc[0]
    for cur in regimes.iloc[1:]:
        mat.loc[prev, cur] += 1
        prev = cur
    return mat.div(mat.sum(axis=1).replace(0, 1), axis=0)
