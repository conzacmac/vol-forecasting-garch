# Forecasting equity volatility: GARCH vs. simple baselines

> **One-line result:** _e.g. "GJR-GARCH with Student-t errors beats EWMA on QLIKE for 4 of 5 assets out of sample (2010–2026), with the gap largest in crisis periods."_ (fill in last)

## Question
Do GARCH-family models forecast next-day volatility better than a simple exponentially weighted moving average, out of sample?

## Data
- Assets: _S&P 500 (^GSPC), AEX (^AEX), ASML, SHEL, JPM_
- Daily adjusted OHLC from Yahoo Finance via `yfinance`, _2005-01-01_ to _2026-12-xx_
- Returns: daily log returns in %. Volatility target ("truth"): squared returns and the Parkinson range estimator

## Method
| Model | Description |
|---|---|
| Rolling 21-day | Sample variance of the last 21 returns |
| EWMA | RiskMetrics, λ = 0.94 |
| GARCH(1,1) | Normal errors, estimated by MLE (also coded by hand as a check) |
| GJR-GARCH(1,1,1) | Adds a leverage term for negative returns; Student-t errors |

- Out-of-sample design: expanding window, re-estimated every 21 trading days, 1-day-ahead forecasts from _2010-01-01_.
- Evaluation: mean MSE and QLIKE losses; Diebold-Mariano tests against EWMA; Mincer-Zarnowitz regressions.

## Results
_Table: mean QLIKE / MSE per model and asset._

_Figure: forecast vs. proxy for the S&P 500, with 2008 and 2020 highlighted._

![forecasts](results/figures/forecast_vs_proxy.png)

_2–4 sentences: what wins, by how much, is it significant, when does it matter most?_

## Limitations
- Daily range or squared-return proxies are noisy; intraday realised variance would be a better target.
- _Parameter estimation risk, choice of start date, Yahoo data quality, ..._

## What I'd do next
- _HAR-RV with intraday data, multi-day horizons, VaR backtests (Kupiec / Christoffersen)._

## How to run
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab                       # then run notebooks/ in order
```

## Repo layout
```
data/            downloaded CSVs (git-ignored)
notebooks/       01_data_loading, 02_stylised_facts, 03_models, 04_evaluation
src/data.py      download + cache, log returns, range-based variance proxies
src/models.py    EWMA, rolling, GARCH / GJR forecasting loops
src/metrics.py   MSE, QLIKE, Diebold-Mariano, summary table
results/figures/ saved plots used in this README
```

## References
- Bollerslev (1986), Generalized autoregressive conditional heteroskedasticity
- Glosten, Jagannathan and Runkle (1993), on the asymmetric GJR model
- Patton (2011), Volatility forecast comparison using imperfect volatility proxies
- Diebold and Mariano (1995), Comparing predictive accuracy
