"""Offline model-quality report (pandas). Reliability table: does a predicted 0.8 really mean ~80% correct?

pandas is an offline-analysis dependency only (`pip install -e ".[ml]"`); nothing on the serving path imports it.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def reliability_table(y: np.ndarray, p: np.ndarray, bins: int = 5) -> Any:  #
    import pandas as pd

    df = pd.DataFrame({"y": np.asarray(y, dtype=float), "p": np.asarray(p, dtype=float)})
    df["bin"] = pd.cut(df["p"], np.linspace(0, 1, bins + 1), include_lowest=True)
    table = (
        df.groupby("bin", observed=True)
        .agg(n=("y", "size"), mean_predicted=("p", "mean"), observed_rate=("y", "mean"))
        .round(3)
    )
    table["gap"] = (table["mean_predicted"] - table["observed_rate"]).abs().round(3)
    return table
