"""Walk-Forward Regime-Switching Allocator.

The honest, deployable version of a Hidden-Markov regime detector: it refits only
on the past, classifies today's regime with the online forward filter, and shows —
in the same chart — how much the old full-history shortcut was inflating returns.

Public API
----------
    from regime.data import demo_prices, load_prices
    from regime.features import build_features
    from regime.walkforward import run_walkforward
    from regime.strategy import build_curves, summary_table
"""

from .features import build_features
from .strategy import build_curves, summary_table
from .walkforward import run_walkforward

__all__ = ["build_features", "run_walkforward", "build_curves", "summary_table"]
__version__ = "0.1.0"
