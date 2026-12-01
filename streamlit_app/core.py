"""Core logic of the Young Investor portfolio: data, backtest, performance measures.

Same methodology as the group notebook (2270_FM_Group_CI_Notebook.ipynb).
No Streamlit in this file, so it can also be imported from a notebook or a script.
"""
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- parameters
START_DATE = "2012-01-01"
END_DATE = "2026-01-01"  # yfinance excludes the end date: last price is 31 Dec 2025

TICKERS = {
    "Global equity": "URTH",
    "EM equity": "EEM",
    "Euro bonds": "EUNH.DE",
    "Gold": "GLD",
}
USD_ASSETS = ["Global equity", "EM equity", "Gold"]  # quoted in USD -> converted to EUR
FX_TICKER = "EURUSD=X"  # USD per 1 EUR
ECB_URL = (
    "https://data-api.ecb.europa.eu/service/data/FM/"
    "D.U2.EUR.4F.KR.DFR.LEV?format=csvdata"
)
DEFAULT_WEIGHTS = {"Global equity": 0.60, "EM equity": 0.15, "Euro bonds": 0.15, "Gold": 0.10}
BENCH_WEIGHTS = {"Global equity": 1.00}

REBALANCING = {
    "Monthly": list(range(1, 13)),
    "Quarterly": [3, 6, 9, 12],
    "Semi-annual": [6, 12],
    "Annual": [12],
    "Never (buy-and-hold)": [],
}

SNAPSHOT = Path(__file__).parent / "data" / "snapshot.csv"


# ---------------------------------------------------------------------- data
def read_ecb(tries: int = 5, wait: float = 6.0) -> pd.DataFrame:
    """ECB deposit facility rate. The ECB API sometimes answers 503 for a moment: retry a few times."""
    import time

    last = None
    for k in range(tries):
        try:
            return pd.read_csv(
                ECB_URL,
                usecols=["TIME_PERIOD", "OBS_VALUE"],
                index_col=0,
                parse_dates=True,
                storage_options={"User-Agent": "Mozilla/5.0"},
            )
        except Exception as exc:  # HTTPError 503, timeouts, ...
            last = exc
            time.sleep(wait * (k + 1))
    raise RuntimeError(f"ECB Data Portal not reachable after {tries} tries: {last}")


def download_live() -> pd.DataFrame:
    """Month-end prices in local currency + EURUSD + ECB deposit facility rate."""
    import yfinance as yf

    data = yf.download(
        list(TICKERS.values()) + [FX_TICKER],
        start=START_DATE,
        end=END_DATE,
        interval="1d",
        auto_adjust=True,
        progress=False,
    )
    if data is None or data.empty:
        raise RuntimeError("Yahoo Finance returned no data")
    daily = data["Close"].copy()
    daily = daily.rename(columns={v: k for k, v in TICKERS.items()})
    daily = daily.rename(columns={FX_TICKER: "EURUSD"})
    prices_local = daily.resample("ME").last()

    ecb = read_ecb()
    dfr = ecb["OBS_VALUE"].sort_index().resample("ME").last().ffill()
    prices_local["DFR"] = dfr.reindex(prices_local.index).ffill()
    return prices_local


def load_snapshot() -> pd.DataFrame:
    return pd.read_csv(SNAPSHOT, index_col=0, parse_dates=True)


def prepare(monthly: pd.DataFrame):
    """From month-end local prices to EUR / USD returns and the monthly risk-free rate."""
    prices_eur = monthly[list(TICKERS)].copy()
    for col in USD_ASSETS:
        prices_eur[col] = monthly[col] / monthly["EURUSD"]

    prices_usd = monthly[list(TICKERS)].copy()
    prices_usd["Euro bonds"] = monthly["Euro bonds"] * monthly["EURUSD"]

    prices_eur = prices_eur.dropna()  # common sample
    prices_usd = prices_usd.loc[prices_eur.index]
    fx = monthly.loc[prices_eur.index, "EURUSD"]

    rtn_eur = prices_eur.pct_change().dropna()
    rtn_usd = prices_usd.pct_change().dropna()
    rf = (monthly["DFR"].shift(1) / 100 / 12).reindex(rtn_eur.index)  # rate known at start of month
    rf.name = "rf"
    return prices_eur, rtn_eur, rtn_usd, rf, fx


# ------------------------------------------------------------------ backtest
def backtest(rtn, target_weights, rebalance_months, transaction_cost):
    w_target = pd.Series(target_weights).reindex(rtn.columns).fillna(0)
    w = w_target.copy()
    result = pd.DataFrame(index=rtn.index, columns=["rtn", "turnover", "tc", "rtn_net"], dtype=float)
    for t in rtn.index:
        r = rtn.loc[t]
        r_p = np.sum(w * r)  # portfolio return in month t
        w_end = w * (1 + r) / (1 + r_p)  # weights drift during the month
        if t.month in rebalance_months:
            turnover = np.sum(np.abs(w_target - w_end))
            w = w_target.copy()
        else:
            turnover = 0.0
            w = w_end
        tc = turnover * transaction_cost
        result.loc[t] = [r_p, turnover, tc, (1 + r_p) * (1 - tc) - 1]
    return result


def cumulative(rtn):
    cum = (1 + rtn).cumprod()
    start = cum.index[0] - pd.offsets.MonthEnd(1)
    return pd.concat([pd.Series(1.0, index=[start]), cum])


def drawdown(cum):
    hwm = cum.cummax()
    return (hwm - cum) / hwm


def performance(rtn, bench_rtn, rf):
    ex = rtn - rf
    ex_b = bench_rtn - rf
    active = rtn - bench_rtn

    ann_rtn = rtn.mean() * 12
    ann_vol = rtn.std() * np.sqrt(12)
    sharpe = ex.mean() / ex.std() * np.sqrt(12)
    beta = np.cov(ex, ex_b)[0, 1] / np.var(ex_b, ddof=1)
    alpha = (ex.mean() - beta * ex_b.mean()) * 12
    info_ratio = active.mean() / active.std() * np.sqrt(12) if active.std() > 1e-12 else np.nan
    max_dd = drawdown(cumulative(rtn)).max()

    return pd.Series(
        {
            "Annualized return (%)": ann_rtn * 100,
            "Annualized volatility (%)": ann_vol * 100,
            "Sharpe ratio": sharpe,
            "Beta": beta,
            "Alpha (% per year)": alpha * 100,
            "Information ratio": info_ratio,
            "Maximum drawdown (%)": max_dd * 100,
            "Final value of 1 EUR": cumulative(rtn).iloc[-1],
        }
    )
