"""Walk-Forward Regime-Switching Allocator — Streamlit UI.

    streamlit run app.py

Pick a market, fit the regimes the honest way (refit on the past only), and read
the one chart that matters: the walk-forward equity curve next to the full-history
"cheating" curve, so the lookahead inflation is impossible to miss.
"""

from __future__ import annotations

import os
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "4")
warnings.filterwarnings("ignore", message="KMeans is known to have a memory leak")

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from regime.data import demo_prices, load_prices
from regime.features import build_features
from regime.model import ALLOCATION
from regime.strategy import (build_curves, performance, regime_stability,
                             summary_table, turnover)
from regime.walkforward import run_walkforward

st.set_page_config(page_title="Regime Allocator", page_icon="📈", layout="wide")

# A stable colour per regime so the ribbon and heatmap read consistently.
REGIME_COLORS = {
    "Trending Up (Bullish)": "#1f9d55",
    "Mean-Reverting / Calm": "#3b82f6",
    "Trending Down (Bearish)": "#e3342f",
    "Volatile / High-Risk": "#6b21a8",
}

st.title("📈 Walk-Forward Regime-Switching Allocator")
st.caption(
    "A Hidden Markov Model decides today's market regime using only the past, then "
    "sets the allocation. The headline chart shows how much a full-history fit "
    "would have flattered the backtest. Educational, not financial advice."
)

with st.sidebar:
    st.header("Data")
    source = st.radio("Source", ["Demo (synthetic)", "Yahoo Finance"], index=0)
    if source == "Yahoo Finance":
        ticker = st.text_input("Ticker", "SPY").strip().upper()
        period = st.selectbox("History", ["5y", "10y", "max"], index=1)
    else:
        seed_data = st.number_input("Synthetic seed", 0, 9999, 7)

    st.header("Model")
    n_states = st.slider("Regimes (HMM states)", 2, 4, 3)
    vol_window = st.slider("Volatility window (days)", 10, 40, 20, step=5)

    st.header("Walk-forward")
    train_frac = st.slider("Initial training fraction", 0.3, 0.7, 0.5, step=0.05)
    refit_every = st.slider("Refit every N days", 5, 63, 21,
                            help="Lower = fresher model but slower. Between refits "
                                 "the regime updates with the online forward step.")
    run = st.button("▶ Run the allocator", type="primary", use_container_width=True)


@st.cache_data(show_spinner=False)
def _prices(source: str, **kw) -> pd.DataFrame:
    if source == "Yahoo Finance":
        return load_prices(kw["ticker"], period=kw["period"])
    return demo_prices(seed=kw["seed_data"])


@st.cache_data(show_spinner=False)
def _run(source, n_states, vol_window, train_frac, refit_every, **kw):
    prices = _prices(source, **kw)
    feats = build_features(prices, vol_window=vol_window)
    out = run_walkforward(feats, n_states=n_states, train_frac=train_frac,
                          refit_every=refit_every)
    out["curves"] = build_curves(out["daily"])
    return out


if not run:
    st.info("Set the options in the sidebar, then click **Run the allocator**. "
            "Demo mode works offline; Yahoo Finance pulls real prices.")
    st.stop()

try:
    kw = ({"ticker": ticker, "period": period} if source == "Yahoo Finance"
          else {"seed_data": seed_data})
    with st.spinner("Walking forward through history, refitting on the past only…"):
        out = _run(source, n_states, vol_window, train_frac, refit_every, **kw)
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not run: {exc}")
    st.stop()

curves = out["curves"]
daily = out["daily"]
label = ticker if source == "Yahoo Finance" else "SYNTH"

# --------------------------------------------------------------------------- #
# Today's call
# --------------------------------------------------------------------------- #
latest = daily.iloc[-1]
st.subheader("📍 Today's regime call")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Regime", latest["regime"])
c2.metric("Model confidence", f"{latest['confidence']:.0%}")
c3.metric("Target allocation", f"{latest['weight']:.0%} invested")
c4.metric("RF second opinion", latest["rf_regime"],
          "agree" if latest["regime"] == latest["rf_regime"] else "differ")

# A plain-English note on the most recent switch.
regs = daily["regime"]
switch_idx = np.where(regs.values[1:] != regs.values[:-1])[0]
if len(switch_idx):
    last_switch = switch_idx[-1] + 1
    when = daily.index[last_switch].date()
    frm, to = regs.iloc[last_switch - 1], regs.iloc[last_switch]
    st.caption(f"Last switch on **{when}**: {frm} → **{to}**. The HMM moves when "
               "recent return and volatility look more like a different state.")
else:
    st.caption("No regime switch in the out-of-sample window — one persistent state.")

# --------------------------------------------------------------------------- #
# Headline: honest vs lookahead equity
# --------------------------------------------------------------------------- #
st.subheader("🏁 The honest chart: walk-forward vs lookahead")
st.caption(
    "Both lines use the same allocation rule. The only difference is *when* the HMM "
    "was allowed to learn. The gap is lookahead bias — pure hindsight that you can't "
    "trade on.")

fig = go.Figure()
fig.add_trace(go.Scatter(x=curves.index, y=curves["honest_equity"],
                         name="Walk-forward (honest)", line=dict(color="#1f9d55", width=2.5)))
fig.add_trace(go.Scatter(x=curves.index, y=curves["cheat_equity"],
                         name="Full-history (lookahead)",
                         line=dict(color="#e3342f", width=2, dash="dash")))
fig.add_trace(go.Scatter(x=curves.index, y=curves["bh_equity"],
                         name="Buy & Hold", line=dict(color="#999", width=1.5)))
fig.update_layout(height=440, yaxis_title="Growth of $1",
                  legend=dict(orientation="h", y=1.02, x=0))
st.plotly_chart(fig, use_container_width=True)

honest_tot = performance(curves["honest_logret"])["total_return"]
cheat_tot = performance(curves["cheat_logret"])["total_return"]
st.info(f"**Lookahead inflated the total return by "
        f"{(cheat_tot - honest_tot):+.1%}** "
        f"(full-history {cheat_tot:+.1%} vs walk-forward {honest_tot:+.1%}). "
        "That difference is the bias the old `regime-detector` quietly carried.")

# --------------------------------------------------------------------------- #
# Metrics table
# --------------------------------------------------------------------------- #
st.subheader("📊 Performance, side by side")
table = summary_table(curves)
fmt = table.copy()
for c in ["Total Return", "Ann. Return", "Ann. Vol", "Max Drawdown"]:
    fmt[c] = (fmt[c] * 100).round(1).astype(str) + "%"
fmt["Sharpe"] = fmt["Sharpe"].round(2)
fmt["Turnover"] = (fmt["Turnover"] * 100).round(2).astype(str) + "%"
st.dataframe(fmt, use_container_width=True)
st.caption(
    f"Regime stability (avg days per regime): "
    f"**{regime_stability(daily['regime']):.0f}**. "
    f"Full refits performed: **{out['n_refits']}**. "
    "The honest run typically trails the lookahead one on return but keeps the "
    "drawdown-control and Sharpe edge over Buy & Hold — that part is real.")

# --------------------------------------------------------------------------- #
# Regime ribbon over price
# --------------------------------------------------------------------------- #
st.subheader("🎨 Regimes over price (out-of-sample)")
rib = go.Figure()
rib.add_trace(go.Scatter(x=daily.index, y=daily["close"], name="Close",
                         line=dict(color="#222", width=1.2)))
# Shade contiguous regime spans.
reg_vals = daily["regime"].values
spans_start = 0
for i in range(1, len(reg_vals) + 1):
    if i == len(reg_vals) or reg_vals[i] != reg_vals[spans_start]:
        rib.add_vrect(x0=daily.index[spans_start], x1=daily.index[i - 1],
                      fillcolor=REGIME_COLORS.get(reg_vals[spans_start], "#ccc"),
                      opacity=0.15, line_width=0)
        spans_start = i
for name, color in REGIME_COLORS.items():
    if name in set(reg_vals):
        rib.add_trace(go.Scatter(x=[None], y=[None], mode="markers",
                                 marker=dict(color=color, size=10), name=name))
rib.update_layout(height=380, yaxis_title=f"{label} price",
                  legend=dict(orientation="h", y=1.02))
st.plotly_chart(rib, use_container_width=True)

# --------------------------------------------------------------------------- #
# Transition heatmap + state table
# --------------------------------------------------------------------------- #
left, right = st.columns([1, 1])
with left:
    st.subheader("🔁 Regime transitions")
    st.caption("P(tomorrow's regime | today's). Strong diagonals = sticky regimes.")
    trans = out["transitions"]
    heat = px.imshow(trans, text_auto=".2f", color_continuous_scale="Blues",
                     aspect="auto", labels=dict(color="prob"))
    heat.update_layout(height=360, coloraxis_showscale=False,
                       xaxis_title="to", yaxis_title="from")
    st.plotly_chart(heat, use_container_width=True)

with right:
    st.subheader("🧭 What each state means")
    st.caption("From the final refit — how the HMM characterized each regime.")
    stats = out["state_stats"].copy()
    stats["ann_return"] = (stats["ann_return"] * 100).round(1).astype(str) + "%"
    stats["ann_vol"] = (stats["ann_vol"] * 100).round(1).astype(str) + "%"
    stats["freq"] = (stats["freq"] * 100).round(1).astype(str) + "%"
    st.dataframe(stats, use_container_width=True)
    st.caption("Allocation rule by regime:")
    st.dataframe(pd.Series(ALLOCATION, name="target weight")
                 .map(lambda w: f"{w:.0%}").to_frame(), use_container_width=True)

# --------------------------------------------------------------------------- #
# HMM vs RF agreement
# --------------------------------------------------------------------------- #
st.subheader("🤝 HMM vs Random-Forest agreement")
st.caption(
    "The RF is trained each refit to imitate the HMM's labels, then classifies "
    "today independently. High agreement means the regimes are learnable from the "
    "features alone — not an artifact of the HMM's smoothing.")
st.metric("Days the two agree", f"{out['agreement']:.1%}")

st.divider()
st.caption(
    "Honest by construction: features are causal, the HMM refits on past data only, "
    "states are mapped to economic names by their own return/vol profile (so labels "
    "stay stable across refits), and the lookahead curve is shown explicitly rather "
    "than hidden. See ../project-specs/06-walkforward-regime-allocator.md.")
