"""Variance forecasting models. Fill these in during the sprint (see the plan).

Every function should return a pd.Series of ONE-STEP-AHEAD variance forecasts,
indexed by the date being forecast, using only information up to the day before.
"""
from __future__ import annotations

import pandas as pd


def ewma_forecast(returns: pd.Series, lam: float = 0.94) -> pd.Series:
    """RiskMetrics EWMA: h_t = lam * h_{t-1} + (1 - lam) * r_{t-1}^2.

    Implemented as a worked example; the forecast for day t uses returns up to t-1.
    """
    r2 = returns**2
    h = r2.ewm(alpha=1 - lam, adjust=False).mean()
    return h.shift(1).dropna().rename("EWMA")


def rolling_hist_forecast(returns: pd.Series, window: int = 21) -> pd.Series:
    """TODO (Fri 11 Dec): rolling sample variance, shifted so day t uses up to t-1."""
    raise NotImplementedError


def garch_mle(returns: pd.Series):
    """TODO (Sat 12 Dec): GARCH(1,1) log-likelihood + scipy.optimize by hand.

    Compare your (omega, alpha, beta) with arch.arch_model(returns).fit().
    """
    raise NotImplementedError


def rolling_arch_forecast(
    returns: pd.Series,
    vol: str = "GARCH",
    o: int = 0,
    dist: str = "normal",
    start: str = "2010-01-01",
    refit_every: int = 21,
) -> pd.Series:
    """TODO (Mon 14 Dec): expanding-window out-of-sample loop with the arch package.

    Hints: arch_model(returns, vol=vol, p=1, o=o, q=1, dist=dist);
    GJR-GARCH is o=1; use res.forecast(horizon=1, reindex=False).
    Re-fit every `refit_every` days; in between, use fixed params to filter.
    """
    raise NotImplementedError
