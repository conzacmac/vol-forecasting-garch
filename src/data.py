"""Data loading and return / volatility-proxy helpers."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def download_ohlc(
    ticker: str,
    start: str = "2005-01-01",
    end: str | None = None,
    cache: bool = True,
    data_dir: Path = DATA_DIR,
) -> pd.DataFrame:
    """Daily adjusted OHLC for one ticker, cached to data/<ticker>.csv.

    Delete the CSV (or pass cache=False) to force a fresh download.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / f"{ticker.replace('^', '')}.csv"
    if cache and path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)

    import yfinance as yf  # imported here so the rest of the module works offline

    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"No data returned for {ticker!r}")
    if isinstance(df.columns, pd.MultiIndex):  # newer yfinance returns (field, ticker)
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df.index.name = "Date"
    df.to_csv(path)
    return df


def load_universe(tickers: list[str], **kwargs) -> dict[str, pd.DataFrame]:
    """Download (or load from cache) several tickers."""
    return {t: download_ohlc(t, **kwargs) for t in tickers}


def log_returns(prices: pd.Series, scale: float = 100.0) -> pd.Series:
    """Daily log returns, in percent by default (arch fits better on % returns)."""
    return (scale * np.log(prices).diff()).dropna().rename("ret")


def parkinson_variance(ohlc: pd.DataFrame, scale: float = 100.0) -> pd.Series:
    """Parkinson (1980) range-based daily variance proxy, in %^2.

    Less noisy than squared returns; use it as one of your 'realised' targets.
    """
    hl = np.log(ohlc["High"] / ohlc["Low"])
    return ((scale**2) * hl**2 / (4 * np.log(2))).rename("parkinson_var")


def garman_klass_variance(ohlc: pd.DataFrame, scale: float = 100.0) -> pd.Series:
    """Garman-Klass (1980) daily variance proxy, in %^2."""
    hl = np.log(ohlc["High"] / ohlc["Low"])
    co = np.log(ohlc["Close"] / ohlc["Open"])
    gk = 0.5 * hl**2 - (2 * np.log(2) - 1) * co**2
    return ((scale**2) * gk).clip(lower=0).rename("gk_var")
