"""
Live tab: up-to-date prices from Alpaca, a moving-average signal on them,
and an Alpaca PAPER trading account (fake money) to practice with.

Setup: put your Alpaca *paper* API keys in Streamlit's Secrets (never in GitHub):
    ALPACA_API_KEY = "..."
    ALPACA_SECRET_KEY = "..."

Free data comes from the IEX exchange only. Educational only, not financial advice.
"""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import streamlit as st

from backtester import demo_prices

MARKET_TZ = "America/New_York"

# label: (amount, unit, how far back to load)
TIMEFRAMES = {
    "1 minute": (1, "Minute", timedelta(days=3)),
    "5 minutes": (5, "Minute", timedelta(days=7)),
    "15 minutes": (15, "Minute", timedelta(days=14)),
    "1 hour": (1, "Hour", timedelta(days=45)),
    "1 day": (1, "Day", timedelta(days=500)),
}


# ---------- Keys and clients ----------

def get_keys() -> tuple[str, str] | None:
    try:
        key, secret = st.secrets["ALPACA_API_KEY"], st.secrets["ALPACA_SECRET_KEY"]
    except Exception:
        return None
    return (key, secret) if key and secret else None


@st.cache_resource
def trading_client(key: str, secret: str):
    from alpaca.trading.client import TradingClient
    return TradingClient(key, secret, paper=True)  # always paper: fake money only


@st.cache_resource
def data_client(key: str, secret: str):
    from alpaca.data.historical import StockHistoricalDataClient
    return StockHistoricalDataClient(key, secret)


# ---------- Data ----------

@st.cache_data(ttl=30, show_spinner=False)
def fetch_bars(symbol: str, tf_label: str, _keys: tuple[str, str] | None, demo: bool) -> pd.DataFrame:
    amount, unit, lookback = TIMEFRAMES[tf_label]
    if demo:
        n = 400
        freq = {"Minute": f"{amount}min", "Hour": "h", "Day": "B"}[unit]
        end = pd.Timestamp.now(tz=MARKET_TZ).floor("D" if unit == "Day" else freq)
        idx = pd.date_range(end=end, periods=n, freq=freq)
        close = demo_prices(days=n, seed=len(symbol)).values * 5
        noise = np.abs(np.random.default_rng(1).normal(0, 0.002, n)) * close
        return pd.DataFrame({"open": close, "high": close + noise, "low": close - noise,
                             "close": close, "volume": 1000}, index=idx)

    from alpaca.data.enums import DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

    req = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=TimeFrame(amount, getattr(TimeFrameUnit, unit)),
        start=datetime.now(timezone.utc) - lookback,
        feed=DataFeed.IEX,  # the free real-time feed
    )
    df = data_client(*_keys).get_stock_bars(req).df
    if df.empty:
        return df
    if isinstance(df.index, pd.MultiIndex):
        df = df.xs(symbol, level=0)
    df.index = pd.to_datetime(df.index).tz_convert(MARKET_TZ)
    return df


def add_signals(df: pd.DataFrame, fast: int, slow: int, kind: str) -> pd.DataFrame:
    df = df.copy()
    if kind == "EMA":
        df["fast"] = df["close"].ewm(span=fast, adjust=False).mean()
        df["slow"] = df["close"].ewm(span=slow, adjust=False).mean()
    else:
        df["fast"] = df["close"].rolling(fast).mean()
        df["slow"] = df["close"].rolling(slow).mean()
    above = (df["fast"] > df["slow"]).astype(int)
    above[df["slow"].isna()] = 0
    df["cross"] = above.diff().fillna(0)  # +1 buy signal, -1 exit signal
    return df.iloc[slow:]


# ---------- UI pieces ----------

def setup_help() -> None:
    st.info("Connect a free Alpaca **paper** account to see live prices and practice trading "
            "with fake money. Or turn on **Demo data** in the sidebar to look around first.")
    st.markdown(
        "1. Sign up at **alpaca.markets** and open your **Paper** account.\n"
        "2. On the paper dashboard, find **API Keys** and generate a new key. "
        "Copy both the key and the secret (the secret is only shown once).\n"
        "3. In Streamlit, open your app → **⋮ → Settings → Secrets** and paste:\n"
    )
    st.code('ALPACA_API_KEY = "your key here"\nALPACA_SECRET_KEY = "your secret here"', language="toml")
    st.caption("Keep keys in Streamlit Secrets only. Never put them in GitHub files or chats.")


def market_status(keys, demo: bool) -> None:
    if demo:
        st.caption("🟡 Demo data. Not real prices.")
        return
    try:
        clock = trading_client(*keys).get_clock()
        if clock.is_open:
            st.caption("🟢 Market open · prices from IEX, refreshed every 60 seconds")
        else:
            nxt = pd.Timestamp(clock.next_open).tz_convert(MARKET_TZ)
            st.caption(f"🔴 Market closed · opens {nxt:%a %b %d, %I:%M %p} ET · showing the last session")
    except Exception as e:
        st.caption(f"Couldn't read market hours ({e})")


# ---------- Futures mode ----------
# Real futures need a futures broker. Futures mode practices with an ETF that
# tracks the same index, sized so its dollar moves match one contract.
# contract: (ETF, dollars per index point, index symbol, fallback index/ETF ratio, name)
FUTURES = {
    "MES": ("SPY", 5, "^GSPC", 10.0, "Micro E-mini S&P 500"),
    "ES": ("SPY", 50, "^GSPC", 10.0, "E-mini S&P 500"),
    "MNQ": ("QQQ", 2, "^NDX", 41.0, "Micro E-mini Nasdaq-100"),
    "NQ": ("QQQ", 20, "^NDX", 41.0, "E-mini Nasdaq-100"),
}


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def index_ratio(index_sym: str, etf: str, fallback: float, demo: bool) -> float:
    """How many index points one dollar of the ETF is worth (e.g. S&P 500 / SPY)."""
    if demo:
        return fallback
    try:
        import yfinance as yf
        data = yf.download([index_sym, etf], period="5d", auto_adjust=False, progress=False)["Close"].dropna()
        ratio = float(data[index_sym].iloc[-1] / data[etf].iloc[-1])
        return ratio if 0.8 * fallback < ratio < 1.2 * fallback else fallback
    except Exception:
        return fallback


def futures_spec(contract: str, demo: bool) -> dict:
    etf, point_value, index_sym, fallback, name = FUTURES[contract]
    ratio = index_ratio(index_sym, etf, fallback, demo)
    return {"contract": contract, "etf": etf, "point_value": point_value, "ratio": ratio,
            "name": name, "shares": max(1, round(point_value * ratio))}


# ---------- Chart and signal ----------

def chart_and_signal(symbol, tf_label, fast, slow, kind, keys, demo, fut=None) -> None:
    try:
        bars = fetch_bars(symbol, tf_label, keys, demo)
    except Exception as e:
        st.error(f"Couldn't load prices for {symbol}: {e}")
        return
    if bars.empty or len(bars) <= slow + 2:
        st.warning(f"Not enough {tf_label} bars for {symbol} yet. Try a bigger bar size.")
        return

    df = add_signals(bars, fast, slow, kind)
    if fut:  # show everything in index points, like a futures chart
        for col in ("open", "high", "low", "close", "fast", "slow"):
            df[col] = df[col] * fut["ratio"]
        fmt = lambda x: f"{x:,.2f}"
        label = f"{fut['contract']} (≈, via {symbol})"
    else:
        fmt = lambda x: f"${x:,.2f}"
        label = symbol

    last = df.iloc[-1]
    trend_up = last["fast"] > last["slow"]
    crosses = df[df["cross"] != 0]

    c1, c2, c3 = st.columns(3)
    prev_close = df["close"].iloc[-2]
    c1.metric(label, fmt(last["close"]), f"{(last['close'] / prev_close - 1):+.2%} last bar")
    c2.metric("Signal", "📈 In uptrend" if trend_up else "📉 Out / downtrend",
              f"fast {last['fast']:,.2f} vs slow {last['slow']:,.2f}", delta_color="off")
    swing_low = df["low"].iloc[-10:].min()
    if fut:
        pts = last["close"] - swing_low
        c3.metric("Possible stop (10-bar low)", fmt(swing_low),
                  f"{pts:,.2f} pts = ${pts * fut['point_value']:,.0f} risk per contract", delta_color="off")
    else:
        c3.metric("Possible stop (10-bar low)", fmt(swing_low),
                  f"{(swing_low / last['close'] - 1):.2%} away", delta_color="off")

    st.line_chart(df[["close", "fast", "slow"]].rename(columns={
        "close": "Price", "fast": f"{kind} {fast}", "slow": f"{kind} {slow}"}))

    if not crosses.empty:
        c = crosses.iloc[-1]
        kind_txt = "BUY signal (fast crossed above slow)" if c["cross"] > 0 else "EXIT signal (fast crossed below slow)"
        st.write(f"**Last signal:** {kind_txt} at {fmt(c['close'])} on {crosses.index[-1]:%b %d, %I:%M %p} ET")
        with st.expander("Recent signals"):
            recent = crosses.tail(10).iloc[::-1]
            st.dataframe(pd.DataFrame({
                "Time (ET)": recent.index.strftime("%b %d %I:%M %p"),
                "Signal": np.where(recent["cross"] > 0, "Buy", "Exit"),
                "Price": recent["close"].round(2),
            }), hide_index=True, width="stretch")
    st.caption("Signals use completed bars. Wait for the bar to close before acting on a cross.")


# ---------- Paper account ----------

def paper_account(keys, demo: bool, symbol: str, fut=None) -> None:
    st.subheader("Paper account (fake money)")
    if demo:
        st.caption("Connect Alpaca keys to use a real paper account. Demo mode can't place orders.")
        return
    try:
        client = trading_client(*keys)
        acct = client.get_account()
        positions = client.get_all_positions()
    except Exception as e:
        st.error(f"Couldn't reach your paper account: {e}. Check that you used *paper* keys.")
        return

    equity, last_equity = float(acct.equity), float(acct.last_equity)
    a1, a2, a3 = st.columns(3)
    a1.metric("Equity", f"${equity:,.2f}", f"{equity - last_equity:+,.2f} today")
    a2.metric("Buying power", f"${float(acct.buying_power):,.2f}")
    a3.metric("Cash", f"${float(acct.cash):,.2f}")

    if positions:
        rows = []
        for p in positions:
            qty, pl = float(p.qty), float(p.unrealized_pl)
            row = {"Symbol": p.symbol, "Shares": qty, "Entry": round(float(p.avg_entry_price), 2),
                   "Now": round(float(p.current_price), 2), "P&L $": round(pl, 2),
                   "P&L %": f"{float(p.unrealized_plpc):+.2%}"}
            if fut and p.symbol == fut["etf"]:
                contracts = qty / fut["shares"]
                row["As futures"] = (f"{contracts:+.2f} {fut['contract']} · "
                                     f"{pl / (fut['point_value'] * abs(contracts)):+,.2f} pts"
                                     if contracts else "")
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.caption("No open positions.")

    with st.form("paper_order"):
        o1, o2, o3 = st.columns(3)
        if fut:
            side = o1.radio("Side", ["Buy (long)", "Sell (short)"], horizontal=True)
            n = o2.number_input(f"{fut['contract']} contracts", 1, 50, 1)
            qty = int(n) * fut["shares"]
            o2.caption(f"= {qty} shares of {fut['etf']}")
            button = f"Place paper {fut['contract']} order"
        else:
            side = o1.radio("Side", ["Buy", "Sell"], horizontal=True)
            qty = int(o2.number_input("Shares", 1, 10_000, 1))
            button = f"Place paper order for {symbol}"
        o3.write("")
        submitted = o3.form_submit_button(button)
    if submitted:
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest
        try:
            order = client.submit_order(MarketOrderRequest(
                symbol=symbol, qty=qty,
                side=OrderSide.BUY if side.startswith("Buy") else OrderSide.SELL,
                time_in_force=TimeInForce.DAY))
            what = f"{int(n)} {fut['contract']} ({qty} {symbol} shares)" if fut else f"{qty} {symbol}"
            st.success(f"Paper order sent: {side} {what} (status: {order.status}). "
                       "If the market is closed, it fills at the next open.")
        except Exception as e:
            st.error(f"Order refused: {e}")

    if any(p.symbol == symbol for p in positions):
        if st.button(f"Close my whole {fut['contract'] if fut else symbol} position"):
            try:
                client.close_position(symbol)
                st.success(f"Closing order sent for {symbol}.")
            except Exception as e:
                st.error(f"Couldn't close: {e}")


# ---------- Tab ----------

def render(demo: bool) -> None:
    keys = get_keys()
    if keys is None and not demo:
        setup_help()
        return

    futures_mode = st.toggle("Futures mode", key="live_futures",
                             help="Practice futures using an ETF sized like one contract.")
    c1, c2, c3, c4, c5 = st.columns([1.2, 1.2, 1, 1, 1])
    fut = None
    if futures_mode:
        contract = c1.selectbox("Contract", list(FUTURES), key="live_contract",
                                format_func=lambda k: f"{k} · {FUTURES[k][4]}")
        fut = futures_spec(contract, demo)
        symbol = fut["etf"]
    else:
        symbol = c1.text_input("Symbol", "SPY", key="live_symbol").strip().upper() or "SPY"
    tf_label = c2.selectbox("Bar size", list(TIMEFRAMES), index=1, key="live_tf")
    kind = c3.selectbox("Average", ["EMA", "SMA"], key="live_kind")
    fast = c4.number_input("Fast", 2, 100, 9, key="live_fast")
    slow = c5.number_input("Slow", 3, 300, 21, key="live_slow")

    if fut:
        st.info(f"**{fut['contract']} practice:** 1 contract = {fut['shares']} shares of {fut['etf']}, "
                f"so each 1-point move in the index ≈ ${fut['point_value']} per contract. "
                f"Prices are shown in index points (≈ {fut['etf']} × {fut['ratio']:.2f}). "
                "Regular market hours only, and real futures leverage and margin aren't copied.")

    market_status(keys, demo)
    if fast >= slow:
        st.error("Fast must be shorter than slow.")
        return

    @st.fragment(run_every=60)
    def live_section():
        chart_and_signal(symbol, tf_label, int(fast), int(slow), kind, keys, demo, fut)

    live_section()
    st.divider()
    paper_account(keys, demo, symbol, fut)
    st.caption("Paper trading only: no real money. Free data covers the IEX exchange, so volume "
               "looks small, but prices track the full market closely. Not financial advice.")
