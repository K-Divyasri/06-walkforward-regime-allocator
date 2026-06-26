"""End-to-end offline check — no internet, no extra services.

    python smoke_test.py

Runs the whole pipeline on synthetic data and asserts the outputs are sane: the
walk-forward produces an out-of-sample regime for every test day, the equity curves
line up, and the lookahead baseline ends up at least as flattering as the honest
one (it has seen the future, after all).
"""

import os
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "4")  # silence KMeans/MKL leak warning
warnings.filterwarnings("ignore", message="KMeans is known to have a memory leak")

from regime.data import demo_prices
from regime.features import build_features
from regime.strategy import build_curves, performance, summary_table
from regime.walkforward import run_walkforward


def main() -> None:
    prices = demo_prices(seed=7)
    feats = build_features(prices, vol_window=20)
    print(f"Loaded {len(prices)} days, {len(feats)} after feature warm-up.")

    out = run_walkforward(feats, n_states=3, train_frac=0.5, refit_every=21, seed=42)
    daily = out["daily"]
    curves = build_curves(daily)

    table = summary_table(curves)
    print("\n=== Strategy comparison ===")
    print(table.round(4).to_string())

    honest = performance(curves["honest_logret"])
    cheat = performance(curves["cheat_logret"])
    inflation = cheat["total_return"] - honest["total_return"]
    print(f"\nFull refits done        : {out['n_refits']}")
    print(f"HMM vs RandomForest agree: {out['agreement']:.1%}")
    print(f"Lookahead inflation      : {inflation:+.2%} total return "
          f"(cheat {cheat['total_return']:+.2%} vs honest {honest['total_return']:+.2%})")

    # --- sanity assertions ------------------------------------------------ #
    n_test = len(daily)
    assert n_test > 50, "out-of-sample window too small"
    assert daily["regime"].notna().all(), "missing regime labels"
    assert daily["weight"].between(0, 1).all(), "weights out of [0,1]"
    assert curves["honest_equity"].notna().all(), "NaNs in honest equity"
    assert 0.0 <= out["agreement"] <= 1.0
    # The cheater saw the future, so it should not end up worse than honest.
    assert cheat["total_return"] >= honest["total_return"] - 1e-9, \
        "lookahead baseline underperformed honest — check the wiring"
    print("\nAll smoke-test assertions passed. [OK]")


if __name__ == "__main__":
    main()
