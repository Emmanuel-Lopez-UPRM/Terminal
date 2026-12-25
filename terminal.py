"""
Mini Terminal: watchlist, charts, backtests and news in your browser.

Setup (keep this file in the same folder as backtester.py):
    pip install streamlit pandas numpy yfinance
    streamlit run terminal.py

Turn on "Demo data" in the sidebar to try it without internet.
Educational only. Not financial advice.
"""

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import streamlit as st

from backtester import demo_prices, load_prices, run_backtest, stats
from futures_backtester import CONTRACTS, ma_signal, max_drawdown, rsi_signal
from futures_backtester import run as run_futures
from live_tab import render as render_live

st.set_page_config(page_title="Mini Terminal", page_icon="📈", layout="wide")

DEFAULT_TICKERS = "SPY, QQQ, AAPL, MSFT, NVDA, TSLA"


# ---------- Data ----------

@st.cache_data(ttl=60, show_spinner="Loading prices...")
def get_prices(tickers: tuple[str, ...], demo: bool) -> pd.DataFrame:
    """About one year of daily closing prices, one column per ticker."""
    if demo:
        dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=260)
        return pd.DataFrame(
            {t: demo_prices(days=260, seed=i).values for i, t in enumerate(tickers)},
            index=dates,
        )
    import yfinance as yf

    data = yf.download(list(tickers), period="1y", auto_adjust=True, progress=False)
    if data.empty:
        return pd.DataFrame()
    close = data["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])
    return close.dropna(how="all")


@st.cache_data(ttl=3600, show_spinner="Loading history...")
def get_history(ticker: str, start: str, demo: bool) -> pd.Series:
    return demo_prices() if demo else load_prices(ticker, start, None)


@st.cache_data(ttl=300, show_spinner="Loading news...")
def get_news(ticker: str, demo: bool) -> list[dict]:
    if demo:
        return [{"title": f"Sample headline about {ticker} #{i}", "publisher": "Demo News",
                 "link": "https://example.com", "time": None} for i in range(1, 4)]
    import yfinance as yf

    items = yf.Ticker(ticker).news or []
    news = []
    for item in items[:10]:
        # yfinance has used two different formats over time; handle both
        c = item.get("content", item)
        provider = c.get("provider")
        url = c.get("canonicalUrl")
        when = c.get("pubDate") or item.get("providerPublishTime")
        if isinstance(when, (int, float)):
            when = datetime.fromtimestamp(when, tz=timezone.utc)
        elif isinstance(when, str):
            when = pd.to_datetime(when, utc=True, errors="coerce")
        news.append({
            "title": c.get("title") or "(no title)",
            "publisher": provider.get("displayName") if isinstance(provider, dict) else item.get("publisher", ""),
            "link": (url.get("url") if isinstance(url, dict) else None) or item.get("link"),
            "time": when,
        })
    return news


def change(series: pd.Series, days_back: int) -> float:
    if len(series) <= days_back:
        return np.nan
    return (series.iloc[-1] / series.iloc[-1 - days_back] - 1) * 100


# ---------- Sidebar ----------

st.sidebar.title("📈 Mini Terminal")
raw = st.sidebar.text_input("Watchlist (comma-separated)", DEFAULT_TICKERS)
tickers = tuple(dict.fromkeys(t.strip().upper() for t in raw.split(",") if t.strip()))
demo = st.sidebar.toggle("Demo data (no internet)", value=False)
if st.sidebar.button("Refresh prices"):
    st.cache_data.clear()
st.sidebar.caption("Prices refresh every 60 seconds. Free data can be delayed.")

watch_tab, live_tab, chart_tab, backtest_tab, futures_tab, news_tab = st.tabs(
    ["Watchlist", "Live", "Chart", "Backtest", "Futures", "News"])

# The Live tab uses Alpaca, so it keeps working even if Yahoo Finance is down
with live_tab:
    render_live(demo)

# Every other tab uses Yahoo Finance
problem = None
if not tickers:
    problem = "Add at least one ticker in the sidebar."
else:
    try:
        prices = get_prices(tickers, demo)
        available = [t for t in tickers if t in prices.columns and prices[t].dropna().size > 1]
        missing = [t for t in tickers if t not in available]
        if not available:
            problem = "No Yahoo Finance data for these tickers right now. The Live tab still works."
    except Exception as e:
        problem = (f"Couldn't load Yahoo Finance prices ({e}). The Live tab still works, "
                   "or turn on Demo data.")
if problem:
    for tab in (watch_tab, chart_tab, backtest_tab, futures_tab, news_tab):
        with tab:
            st.warning(problem)
    st.stop()


# ---------- Watchlist ----------

with watch_tab:
    if missing:
        st.warning(f"No data for: {', '.join(missing)}. Check the symbols.")
    cols = st.columns(min(len(available), 6))
    for col, t in zip(cols, available[:6]):
        s = prices[t].dropna()
        col.metric(t, f"${s.iloc[-1]:,.2f}", f"{change(s, 1):+.2f}%")

    rows = []
    for t in available:
        s = prices[t].dropna()
        rows.append({
            "Ticker": t,
            "Price": s.iloc[-1],
            "Day %": change(s, 1),
            "1 month %": change(s, 21),
            "1 year %": (s.iloc[-1] / s.iloc[0] - 1) * 100,
            "Last 3 months": s.iloc[-63:].round(2).tolist(),
        })
    pct = "%+.2f%%"
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
        column_config={
            "Price": st.column_config.NumberColumn(format="$%.2f"),
            "Day %": st.column_config.NumberColumn(format=pct),
            "1 month %": st.column_config.NumberColumn(format=pct),
            "1 year %": st.column_config.NumberColumn(format=pct),
            "Last 3 months": st.column_config.LineChartColumn(),
        },
    )


# ---------- Chart ----------

with chart_tab:
    t = st.selectbox("Ticker", available, key="chart_ticker")
    s = prices[t].dropna()
    chart = pd.DataFrame({"Price": s, "50-day avg": s.rolling(50).mean(),
                          "200-day avg": s.rolling(200).mean()})
    st.line_chart(chart)
    st.caption("When the 50-day average crosses above the 200-day, traders call it a "
               "'golden cross'; below is a 'death cross'. Your backtest tests that idea.")


# ---------- Backtest ----------

with backtest_tab:
    c1, c2, c3, c4 = st.columns(4)
    t = c1.selectbox("Ticker", available, key="bt_ticker")
    fast = c2.number_input("Fast average (days)", 5, 150, 50)
    slow = c3.number_input("Slow average (days)", 20, 400, 200)
    fee_pct = c4.number_input("Fee per trade (%)", 0.0, 2.0, 0.10, step=0.05)
    start = st.date_input("Start date", pd.Timestamp("2015-01-01"))

    if fast >= slow:
        st.error("The fast average must be shorter than the slow one.")
    else:
        hist = get_history(t, str(start), demo)
        if len(hist) <= slow + 1:
            st.error("Not enough history for these settings. Pick an earlier start date.")
        else:
            bt = run_backtest(hist, int(fast), int(slow), fee_pct / 100)
            st.line_chart(bt[["strategy_equity", "buyhold_equity"]].rename(
                columns={"strategy_equity": "Strategy", "buyhold_equity": "Buy & hold"}))
            table = pd.DataFrame({
                "Strategy": stats(bt["strategy_ret"], bt["strategy_equity"]),
                "Buy & hold": stats(bt["market_ret"], bt["buyhold_equity"]),
            })
            st.table(table)
            won = bt["strategy_equity"].iloc[-1] > bt["buyhold_equity"].iloc[-1]
            msg = "beat" if won else "did not beat"
            st.write(f"**The strategy {msg} buy-and-hold** with "
                     f"{int(bt['trade'].sum())} trades, in the market "
                     f"{bt['position'].mean():.0%} of the time.")
            st.caption("Past results don't predict future results.")


# ---------- News ----------

with news_tab:
    t = st.selectbox("Ticker", available, key="news_ticker")
    news = get_news(t, demo)
    if not news:
        st.info("No recent news found.")
    for n in news:
        when = n["time"].strftime("%b %d, %H:%M UTC") if n["time"] is not None and not pd.isna(n["time"]) else ""
        meta = " · ".join(x for x in [n["publisher"], when] if x)
        st.markdown(f"**[{n['title']}]({n['link']})**  \n{meta}" if n["link"] else f"**{n['title']}**  \n{meta}")
        st.divider()


# Futures goes last in the code (it can stop the script if its data fails)
# ---------- Futures ----------

def usd(x: float) -> str:
    return f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"


with futures_tab:
    c1, c2, c3 = st.columns(3)
    market = c1.selectbox("Market", list(CONTRACTS), index=1,
                          format_func=lambda m: f"{m} · {CONTRACTS[m][2]}")
    strat = c2.selectbox("Strategy", ["Moving average", "RSI"])
    account = c3.number_input("Account ($)", 500, 1_000_000, 10_000, step=1000)
    c4, c5, c6 = st.columns(3)
    contracts = c4.number_input("Contracts", 1, 50, 1)
    commission = c5.number_input("Commission per contract per side ($)", 0.0, 10.0, 1.25, step=0.25)
    fstart = c6.date_input("Start date", pd.Timestamp("2015-01-01"), key="fut_start")

    a, b, c = st.columns(3)
    if strat == "Moving average":
        ffast = a.number_input("Fast average (days)", 5, 150, 50, key="ffast")
        fslow = b.number_input("Slow average (days)", 20, 400, 200, key="fslow")
        short = c.toggle("Go short in downtrends")
    else:
        period = a.number_input("RSI period", 2, 50, 14)
        buy_lvl = b.number_input("Buy when RSI below", 5, 50, 30)
        exit_lvl = c.number_input("Sell when RSI above", 30, 95, 55)

    symbol, point_value, desc = CONTRACTS[market]
    try:
        close = get_history(symbol, str(fstart), demo)
    except Exception as e:
        st.error(f"Couldn't load {symbol} prices ({e}). Try Demo data.")
        st.stop()
    if demo:
        close = close * 40  # roughly index-futures-sized prices

    if strat == "Moving average" and ffast >= fslow:
        st.error("The fast average must be shorter than the slow one.")
    else:
        signal = (ma_signal(close, int(ffast), int(fslow), short) if strat == "Moving average"
                  else rsi_signal(close, int(period), buy_lvl, exit_lvl))
        fdf, trades, blown_at = run_futures(close, signal, point_value, int(contracts),
                                            commission, float(account))
        net = fdf["equity"].iloc[-1] - account
        hold_net = fdf["hold_equity"].iloc[-1] - account
        dd, dd_pct = max_drawdown(fdf["equity"])
        pnls = np.array([t["pnl"] for t in trades]) if trades else np.array([])
        win_rate = (pnls > 0).mean() if len(pnls) else 0

        st.caption(f"{market}: ${point_value:,} per point × {int(contracts)} contract(s)")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Net profit", usd(net), f"{net / account:+.0%} of account")
        m2.metric("Buy & hold", usd(hold_net), f"{hold_net / account:+.0%} of account")
        m3.metric("Worst drawdown", usd(dd), f"{dd_pct:.0%} from peak", delta_color="off")
        m4.metric("Win rate", f"{win_rate:.0%}", f"{len(trades)} trades", delta_color="off")

        st.line_chart(fdf[["equity", "hold_equity"]].rename(
            columns={"equity": "Strategy", "hold_equity": "Buy & hold"}))

        if blown_at is not None:
            st.error(f"Account blown on {blown_at:%Y-%m-%d}: losses wiped out the full {usd(account)}.")
        elif dd_pct < -0.5:
            st.warning("Drawdown over 50% of the account. Try a bigger account or fewer contracts.")
        verdict = "beat" if net > hold_net else "did not beat"
        st.write(f"**The strategy {verdict} holding {int(contracts)} contract(s) long.**")

        if trades:
            with st.expander("Every trade"):
                st.dataframe(pd.DataFrame([{
                    "Entry": f"{t['entry']:%Y-%m-%d}", "Exit": f"{t['exit']:%Y-%m-%d}",
                    "Side": t["side"], "P&L ($)": round(t["pnl"]),
                } for t in trades]), hide_index=True, width="stretch")
        st.caption("Yahoo stitches contracts together, so prices can jump on roll dates. "
                   "Past results don't predict future results. Not financial advice.")
