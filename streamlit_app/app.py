"""Young Investor Portfolio - interactive backtest (2270 Financial Modeling, group CI).

Run locally:   streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import core

TEAL, SLATE, RED, AMBER = "#0F766E", "#64748B", "#B42318", "#B45309"

st.set_page_config(page_title="Young Investor Portfolio", page_icon="📈", layout="wide")


# ---------------------------------------------------------------------- data
@st.cache_data(ttl=24 * 3600, show_spinner="Downloading prices from Yahoo Finance and the ECB…")
def get_data():
    try:
        return core.download_live(), "live"
    except Exception:
        if core.SNAPSHOT.exists():
            return core.load_snapshot(), "snapshot"
        raise


try:
    monthly, source = get_data()
except Exception as exc:
    st.error(
        "The price data could not be downloaded, and there is no saved snapshot to fall back on. "
        "Check the internet connection and reload, or run `python make_snapshot.py` once "
        "and commit `data/snapshot.csv` to the repository."
    )
    st.caption(f"Technical detail: {exc}")
    st.stop()

prices_eur, rtn_eur_all, rtn_usd_all, rf_all, fx_all = core.prepare(monthly)

# ------------------------------------------------------------------- sidebar
st.sidebar.header("Portfolio")
w_inputs = {}
defaults = core.DEFAULT_WEIGHTS
labels = {
    "Global equity": "Global equity (MSCI World, URTH)",
    "EM equity": "Emerging markets (MSCI EM, EEM)",
    "Euro bonds": "Euro government bonds (EUNH)",
    "Gold": "Gold (GLD)",
}
for name in core.TICKERS:
    w_inputs[name] = st.sidebar.slider(f"{labels[name]} (%)", 0, 100, int(defaults[name] * 100), step=5)
total = sum(w_inputs.values())
if total == 100:
    st.sidebar.success("Weights add up to 100%")
else:
    st.sidebar.error(f"Weights add up to {total}%. Adjust the sliders to reach 100%.")

st.sidebar.header("Implementation")
reb_name = st.sidebar.selectbox("Rebalancing", list(core.REBALANCING), index=1)
cost_pct = st.sidebar.slider("Transaction cost (% of amount traded)", 0.00, 1.00, 0.10, step=0.05)

st.sidebar.header("Period")
idx = rtn_eur_all.index
d0, d1 = idx[0].to_pydatetime(), idx[-1].to_pydatetime()
start, end = st.sidebar.slider("Sample", min_value=d0, max_value=d1, value=(d0, d1), format="MMM YYYY")

# ---------------------------------------------------------------------- page
st.title("Young Investor Portfolio")
st.write(
    "A long-term portfolio of four liquid ETFs for a European investor, backtested in euro. "
    "Change the weights, rebalancing rule, costs or period on the left and every number and chart updates."
)

if total != 100:
    st.warning("The results are hidden until the weights add up to 100%.")
    st.stop()

mask = (idx >= pd.Timestamp(start)) & (idx <= pd.Timestamp(end))
rtn_eur, rtn_usd, rf = rtn_eur_all[mask], rtn_usd_all[mask], rf_all[mask]
if len(rtn_eur) < 24:
    st.warning("The selected period is shorter than 24 months. Widen it to get meaningful statistics.")
    st.stop()

weights = {k: v / 100 for k, v in w_inputs.items()}
cost = cost_pct / 100
months = core.REBALANCING[reb_name]

strategy = core.backtest(rtn_eur, weights, months, cost)
bench = core.backtest(rtn_eur, core.BENCH_WEIGHTS, [], 0)
s_net, s_gross, b_net = strategy["rtn_net"], strategy["rtn"], bench["rtn_net"]

perf = pd.DataFrame(
    {
        "Strategy (net)": core.performance(s_net, b_net, rf),
        "Strategy (gross)": core.performance(s_gross, b_net, rf),
        "Benchmark (100% MSCI World)": core.performance(b_net, b_net, rf),
    }
)

src_note = "Source: Yahoo Finance, ECB; own calculations."
if source == "snapshot":
    st.info("Live download was unavailable, so the app is showing the saved data snapshot.")

tab_res, tab_cost, tab_fx, tab_method = st.tabs(
    ["Results", "Costs and rebalancing", "Currency risk", "Method and data"]
)


def style(fig, ytitle, pct=False):
    fig.update_layout(
        template="simple_white",
        height=380,
        margin=dict(l=10, r=10, t=30, b=10),
        yaxis_title=ytitle,
        hovermode="x unified",
        legend=dict(orientation="h", y=1.1, x=0),
    )
    if pct:
        fig.update_yaxes(ticksuffix="%")
    return fig


# ------------------------------------------------------------------- results
with tab_res:
    p, b = perf["Strategy (net)"], perf["Benchmark (100% MSCI World)"]
    c = st.columns(5)
    c[0].metric("Final value of 1 EUR", f"{p['Final value of 1 EUR']:.2f}",
                f"{p['Final value of 1 EUR'] - b['Final value of 1 EUR']:+.2f} vs benchmark", delta_color="off")
    c[1].metric("Annualized return", f"{p['Annualized return (%)']:.1f}%",
                f"{p['Annualized return (%)'] - b['Annualized return (%)']:+.1f} pp vs benchmark", delta_color="off")
    c[2].metric("Annualized volatility", f"{p['Annualized volatility (%)']:.1f}%",
                f"{p['Annualized volatility (%)'] - b['Annualized volatility (%)']:+.1f} pp vs benchmark", delta_color="off")
    c[3].metric("Sharpe ratio", f"{p['Sharpe ratio']:.2f}",
                f"{p['Sharpe ratio'] - b['Sharpe ratio']:+.2f} vs benchmark", delta_color="off")
    c[4].metric("Maximum drawdown", f"-{p['Maximum drawdown (%)']:.1f}%",
                f"{b['Maximum drawdown (%)'] - p['Maximum drawdown (%)']:+.1f} pp vs benchmark", delta_color="off")

    cum = pd.DataFrame({"Portfolio (net of costs)": core.cumulative(s_net),
                        "Benchmark: 100% MSCI World": core.cumulative(b_net)})
    fig = go.Figure()
    fig.add_scatter(x=cum.index, y=cum.iloc[:, 0], name=cum.columns[0], line=dict(color=TEAL, width=2.5))
    fig.add_scatter(x=cum.index, y=cum.iloc[:, 1], name=cum.columns[1], line=dict(color=SLATE, width=2, dash="dash"))
    st.subheader("Growth of 1 EUR")
    st.plotly_chart(style(fig, "Value of 1 EUR invested"), width="stretch")

    dd_s = core.drawdown(core.cumulative(s_net)) * -100
    dd_b = core.drawdown(core.cumulative(b_net)) * -100
    fig = go.Figure()
    fig.add_scatter(x=dd_s.index, y=dd_s, name="Portfolio", fill="tozeroy",
                    line=dict(color=RED, width=1.8), fillcolor="rgba(180,35,24,0.15)")
    fig.add_scatter(x=dd_b.index, y=dd_b, name="Benchmark", line=dict(color=SLATE, width=1.5, dash="dash"))
    st.subheader("Drawdown from the high water mark")
    st.plotly_chart(style(fig, "Drawdown", pct=True), width="stretch")

    st.subheader("Performance measures")
    st.dataframe(perf.round(2), width="stretch")
    st.caption(f"{src_note} {rtn_eur.index[0]:%b %Y} to {rtn_eur.index[-1]:%b %Y}, monthly data in EUR.")

    export = pd.DataFrame({"portfolio_net": s_net, "portfolio_gross": s_gross, "benchmark": b_net, "risk_free_monthly": rf})
    st.download_button("Download monthly returns (CSV)", export.to_csv().encode(), "monthly_returns.csv", "text/csv")

# --------------------------------------------------------------------- costs
with tab_cost:
    n_years = len(strategy) / 12
    c = st.columns(3)
    c[0].metric("Rebalancing dates", int((strategy["turnover"] > 0).sum()))
    c[1].metric("Average turnover per year", f"{strategy['turnover'].sum() / n_years:.1%}")
    c[2].metric("Cost of trading per year", f"{(s_gross.mean() - s_net.mean()) * 12:.3%}")

    rows = []
    for name, m in core.REBALANCING.items():
        bt = core.backtest(rtn_eur, weights, m, cost)
        pf = core.performance(bt["rtn_net"], b_net, rf)
        rows.append([name, bt["turnover"].sum() / n_years * 100, pf["Annualized return (%)"],
                     pf["Annualized volatility (%)"], pf["Sharpe ratio"]])
    freq = pd.DataFrame(rows, columns=["Rebalancing", "Turnover per year (%)", "Annualized return (%)",
                                       "Annualized volatility (%)", "Sharpe ratio"]).set_index("Rebalancing")
    st.subheader("What if we rebalanced more or less often?")
    st.dataframe(freq.round(2), width="stretch")
    st.caption("Same weights, costs and period as in the sidebar. Only the rebalancing frequency changes.")

# ------------------------------------------------------------------ currency
with tab_fx:
    strategy_usd = core.backtest(rtn_usd, weights, months, cost)
    fx_df = pd.DataFrame({"Measured in EUR": core.cumulative(s_net),
                          "Measured in USD": core.cumulative(strategy_usd["rtn_net"])})
    fig = go.Figure()
    fig.add_scatter(x=fx_df.index, y=fx_df.iloc[:, 0], name=fx_df.columns[0], line=dict(color=TEAL, width=2.5))
    fig.add_scatter(x=fx_df.index, y=fx_df.iloc[:, 1], name=fx_df.columns[1], line=dict(color=AMBER, width=2, dash="dot"))
    st.subheader("The same portfolio, seen by a euro investor and a dollar investor")
    st.plotly_chart(style(fig, "Value of 1 unit invested"), width="stretch")

    # the exchange rate at the start of the first return month, as in the notebook
    fx = fx_all[(fx_all.index >= rtn_eur.index[0] - pd.offsets.MonthEnd(1)) & (fx_all.index <= rtn_eur.index[-1])]
    c = st.columns(3)
    c[0].metric("EUR/USD over the period", f"{fx.iloc[0]:.3f} to {fx.iloc[-1]:.3f}", f"{fx.iloc[-1] / fx.iloc[0] - 1:+.1%}", delta_color="off")
    c[1].metric("Annualized return, EUR", f"{s_net.mean() * 12:.2%}")
    c[2].metric("Annualized return, USD", f"{strategy_usd['rtn_net'].mean() * 12:.2%}")
    st.caption("Three of the four ETFs are priced in USD. The gap between the lines is the effect of the exchange rate.")

# -------------------------------------------------------------------- method
with tab_method:
    st.markdown(
        """
**Assets.** MSCI World (`URTH`), MSCI Emerging Markets (`EEM`), euro-area government bonds (`EUNH.DE`) and gold (`GLD`).
Benchmark: 100% `URTH` in EUR, never traded.

**Data.** Daily split- and dividend-adjusted prices from Yahoo Finance (`yfinance`), reduced to the last price of each month.
USD prices are converted with the EUR/USD rate of the same day: `P_EUR = P_USD / EURUSD`.
The risk-free rate is the ECB deposit facility rate, read from the ECB Data Portal and taken at the end of the previous month.

**Backtest.** Simple monthly returns. Weights are decided at the end of the previous month, so there is no look-ahead bias.
During a month the weights drift: `w_end = w (1 + R) / (1 + R_p)`. On rebalancing dates they are reset to the targets;
turnover is the sum of absolute weight changes and the cost is turnover times the transaction cost.
The cost of the first purchase is ignored for both the portfolio and the benchmark.

**Measures.** Annualized return (mean × 12), volatility (std × √12), Sharpe ratio (excess return, × √12), beta and CAPM alpha
against the benchmark, information ratio, maximum drawdown from the high water mark.

**Disclaimer.** University exercise. Past performance does not predict future results and nothing here is investment advice.
        """
    )
    st.caption(f"Data status: {'live download' if source == 'live' else 'saved snapshot'}. "
               f"Sample: {prices_eur.index[0]:%B %Y} to {prices_eur.index[-1]:%B %Y}.")
