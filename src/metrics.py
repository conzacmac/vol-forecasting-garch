"""Forecast evaluation for variance forecasts.

All functions take the realised proxy (sigma2) and the forecast (h) as
variances on the same scale, aligned on the same dates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def _align(sigma2: pd.Series, h: pd.Series) -> tuple[pd.Series, pd.Series]:
    df = pd.concat([sigma2, h], axis=1, join="inner").dropna()
    return df.iloc[:, 0], df.iloc[:, 1]


def mse_loss(sigma2: pd.Series, h: pd.Series) -> pd.Series:
    """Per-period squared error on variances."""
    s, f = _align(sigma2, h)
    return (s - f) ** 2


def qlike_loss(sigma2: pd.Series, h: pd.Series) -> pd.Series:
    """Per-period QLIKE loss (Patton 2011 normalisation; 0 at a perfect forecast).

    QLIKE = sigma2/h - log(sigma2/h) - 1. Robust to noise in the proxy,
    and penalises under-prediction of variance more than over-prediction.
    """
    s, f = _align(sigma2, h)
    ratio = (s / f).clip(lower=1e-12)  # a zero proxy (e.g. squared return of 0) would give log(0)
    return ratio - np.log(ratio) - 1


def diebold_mariano(loss_a: pd.Series, loss_b: pd.Series, lag: int | None = None) -> dict:
    """Diebold-Mariano test of equal predictive accuracy, 1-step forecasts.

    d = loss_a - loss_b. Negative mean => model A is better.
    Uses a Newey-West long-run variance.
    """
    d = pd.concat([loss_a, loss_b], axis=1, join="inner").dropna()
    d = (d.iloc[:, 0] - d.iloc[:, 1]).to_numpy()
    n = len(d)
    if lag is None:
        lag = int(np.floor(4 * (n / 100) ** (2 / 9)))
    d_bar = d.mean()
    dc = d - d_bar
    lrv = dc @ dc / n
    for k in range(1, lag + 1):
        w = 1 - k / (lag + 1)
        lrv += 2 * w * (dc[k:] @ dc[:-k]) / n
    stat = d_bar / np.sqrt(lrv / n)
    p = 2 * (1 - stats.norm.cdf(abs(stat)))
    return {"mean_diff": d_bar, "dm_stat": stat, "p_value": p, "n": n}


def summary_table(sigma2: pd.Series, forecasts: dict[str, pd.Series]) -> pd.DataFrame:
    """Mean MSE and QLIKE for each model, sorted by QLIKE."""
    rows = {
        name: {"MSE": mse_loss(sigma2, h).mean(), "QLIKE": qlike_loss(sigma2, h).mean()}
        for name, h in forecasts.items()
    }
    return pd.DataFrame(rows).T.sort_values("QLIKE")
