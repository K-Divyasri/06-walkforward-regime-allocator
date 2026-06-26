# 📈 Walk-Forward Regime-Switching Allocator

A market regime detector that's honest about what it would have known *at the time*.

A Hidden Markov Model splits the market into a few hidden "moods" — calm bull,
choppy, crisis — and the allocator stays invested in the calm ones and steps aside
in the storms. The catch with most tutorials (and with this repo's own earlier
`regime-detector`) is that they fit the model on the **whole history** and then
backtest on it. The model has already seen every crash before it labels the days
leading up to it. This project fixes that with a strict **walk-forward** loop and,
crucially, shows you the size of the bias it removes.

> ⚠️ **Educational project, not financial advice.**

---

## The honest result, up front

Run it and you'll see three equity curves:

- **Walk-forward (honest)** — the deployable one. Refit on the past only.
- **Full-history (lookahead)** — the old shortcut, fit on everything at once.
- **Buy & Hold.**

The lookahead curve sits **well above** the honest one — on the synthetic demo that
gap is roughly **+30–35% of total return, pure hindsight**. What survives honestly
is the part that matters: the walk-forward allocator keeps a **better Sharpe and a
shallower max drawdown than Buy & Hold** by sitting out the high-volatility regime.
Naming your own earlier project's flaw and measuring it is the whole point.

---

## How it stays honest

- **Causal features.** Return and rolling volatility at day *t* use only data up to
  *t*. Z-scoring is done per-window on training rows only.
- **Refit on the past.** At each step the HMM is fit on data ≤ *t*; today's regime
  comes from the **forward filter** (no future), and the position applies to the
  *next* bar.
- **Online updates.** Between full refits the belief is advanced one day at a time
  with the incremental forward step — the cheap, deployable path, not a re-scan.
- **Stable labels.** Raw HMM state ids are arbitrary and flip between refits, so
  every state is mapped to an economic name (Bullish / Calm / Bearish / Volatile)
  from its *own* return and volatility — the same rule every refit.
- **The bias is shown, not hidden.** The cheating full-history curve is drawn right
  next to the honest one so the lookahead inflation is a number you can read off.

---

## The HMM is built from scratch

`regime/hmm.py` is a small, full-covariance Gaussian HMM in NumPy — Baum-Welch
(EM) for fitting, forward-backward and Viterbi for decoding, and an incremental
forward filter for online classification. No `hmmlearn` dependency. The point of a
project about *honest* regime detection is to not treat the model as a black box —
and the from-scratch forward filter is exactly the piece a Viterbi-on-everything
shortcut would hide.

---

## Project structure

```
06-walkforward-regime-allocator/
├── app.py                # Streamlit UI: honest-vs-lookahead, ribbon, transitions
├── requirements.txt
├── smoke_test.py         # offline end-to-end check (synthetic data)
└── regime/
    ├── hmm.py            # from-scratch Gaussian HMM (Baum-Welch, Viterbi, forward filter)
    ├── data.py           # synthetic + yfinance loaders
    ├── features.py       # causal return/vol features + per-window standardizing
    ├── model.py          # per-state describe/label + allocation rule
    ├── walkforward.py    # honest rolling refit + cheating baseline + RF second opinion
    └── strategy.py       # equity curves, Sharpe/drawdown/turnover/stability
```

---

## Run it locally

```bash
cd 06-walkforward-regime-allocator

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS/Linux

pip install -r requirements.txt

python smoke_test.py            # offline sanity check
streamlit run app.py            # UI at http://localhost:8501
```

Leave the source on **Demo (synthetic)** for a guaranteed first run, then switch to
**Yahoo Finance** (`SPY`, `QQQ`, `BTC-USD`).

---

## Use it from code

```python
from regime.data import demo_prices, load_prices
from regime.features import build_features
from regime.walkforward import run_walkforward
from regime.strategy import build_curves, summary_table

prices = demo_prices()                       # or load_prices("SPY", period="10y")
feats  = build_features(prices, vol_window=20)

out    = run_walkforward(feats, n_states=3, train_frac=0.5, refit_every=21)
curves = build_curves(out["daily"])

print(summary_table(curves))                 # honest vs lookahead vs buy & hold
```

---

## Deploy it free

- **Streamlit Community Cloud** (no card): point it at `app.py`. If the repo holds
  the whole `learning` folder, set the main file to
  `06-walkforward-regime-allocator/app.py` and copy `requirements.txt` to the repo
  root (Cloud reads it from there).
- **Hugging Face Spaces** (Streamlit SDK, no card).
- **Docker** on Render/Railway/Fly — `Dockerfile` reads `$PORT`.

No paid APIs: synthetic data plus Yahoo Finance.

---

## Relationship to the rest of the repo

This is project **#06** in `../project-specs/`. It's the production-honest successor
to `regime-detector` and shares the no-lookahead / cost-aware discipline of the
**#08 backtesting framework** and the fair-comparison philosophy of the **#11 algo
zoo**.

## Honest limitations

- Daily bars and two features (return, vol); adding breadth/credit spreads is a
  natural extension.
- Refitting the HMM on long histories is the slow path — raise "refit every N".
- The allocation map is deliberately simple (a transparent rule, not an optimizer).
- Synthetic data has cleaner regimes than real markets — expect noisier switches on
  live tickers, which is the honest reality.

## License
MIT — do whatever you like, no warranty.
