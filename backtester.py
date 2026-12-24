"""
Simple backtester: moving-average crossover vs. buy-and-hold.

Strategy: own the stock when the fast moving average is above the slow one,
sit in cash otherwise. Trades happen the day AFTER the signal (no peeking
at the future), and every buy or sell pays a fee.

Setup:
    pip install pandas numpy yfinance matplotlib

Examples:
    python backtester.py SPY
    python backtester.py AAPL --start 2018-01-01 --fast 10 --slow 30
    python backtester.py SPY --plot          # also saves a chart
    python backtester.py --demo              # fake prices, no internet needed

Educational only. Past results don't predict future results.
"""

import argparse

import numpy as np
import pandas as pd

TRADING_DAYS = 252


# ---------- Data ----------

def load_prices(ticker: str, start: str, end: str | None) -> pd.Series:
    import yfinance as yf

    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if df.empty:
        raise SystemExit(f"No data found for {ticker}. Check the ticker or dates.")
    close = df["Close"]
    if isinstance(close, pd.DataFrame):  # newer yfinance returns one column per ticker
        close = close.iloc[:, 0]
    close.name = ticker
    return close.dropna()


def demo_prices(days: int = 2520, seed: int = 42) -> pd.Series:
    """About 10 years of random-walk prices, for testing without internet."""
    rng = np.random.default_rng(seed)
    daily_returns = rng.normal(0.0003, 0.012, days)
    dates = pd.bdate_range("2015-01-01", periods=days)
    return pd.Series(100 * np.exp(np.cumsum(daily_returns)), index=dates, name="DEMO")


# ---------- Backtest ----------

def run_backtest(close: pd.Series, fast: int, slow: int, fee: float) -> pd.DataFrame:
    if fast >= slow:
        raise SystemExit("--fast must be smaller than --slow")
    if len(close) <= slow + 1:
        raise SystemExit("Not enough price history for these moving averages.")

    df = pd.DataFrame({"close": close})
    df["fast_ma"] = close.rolling(fast).mean()
    df["slow_ma"] = close.rolling(slow).mean()

    # 1 = want to own the stock, 0 = want cash
    df["signal"] = (df["fast_ma"] > df["slow_ma"]).astype(int)
    # Act on yesterday's signal, so today's price isn't used to decide today's trade
    df["position"] = df["signal"].shift(1).fillna(0)

    df["market_ret"] = df["close"].pct_change().fillna(0)
    trades = df["position"].diff().abs().fillna(0)  # 1 on each buy or sell day
    df["strategy_ret"] = df["position"] * df["market_ret"] - trades * fee
    df["trade"] = trades

    # Drop the warm-up period before the slow average exists
    df = df.iloc[slow:].copy()
    df["strategy_equity"] = (1 + df["strategy_ret"]).cumprod()
    df["buyhold_equity"] = (1 + df["market_ret"]).cumprod()
    return df


# ---------- Results ----------

def stats(returns: pd.Series, equity: pd.Series) -> dict:
    years = len(returns) / TRADING_DAYS
    total = equity.iloc[-1] - 1
    cagr = equity.iloc[-1] ** (1 / years) - 1 if years > 0 else np.nan
    drawdown = (equity / equity.cummax() - 1).min()
    vol = returns.std()
    sharpe = returns.mean() / vol * np.sqrt(TRADING_DAYS) if vol > 0 else np.nan
    return {
        "Total return": f"{total:+.1%}",
        "Yearly return (CAGR)": f"{cagr:+.1%}",
        "Worst drop (max drawdown)": f"{drawdown:.1%}",
        "Sharpe ratio": f"{sharpe:.2f}",
    }


def report(df: pd.DataFrame, name: str, fast: int, slow: int, fee: float, capital: float) -> None:
    strat = stats(df["strategy_ret"], df["strategy_equity"])
    hold = stats(df["market_ret"], df["buyhold_equity"])

    print(f"\n{name}: {df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}")
    print(f"Strategy: {fast}/{slow}-day moving-average crossover, fee {fee:.2%} per trade\n")
    print(f"{'':28}{'Strategy':>12}{'Buy & hold':>14}")
    for key in strat:
        print(f"{key:28}{strat[key]:>12}{hold[key]:>14}")

    end_strat = capital * df["strategy_equity"].iloc[-1]
    end_hold = capital * df["buyhold_equity"].iloc[-1]
    print(f"{'$' + format(capital, ',.0f') + ' became':28}{'$' + format(end_strat, ',.0f'):>12}"
          f"{'$' + format(end_hold, ',.0f'):>14}")
    print(f"\nTrades: {int(df['trade'].sum())}   "
          f"Time in the market: {df['position'].mean():.0%}")

    winner = "beat" if end_strat > end_hold else "did NOT beat"
    print(f"\nResult: the strategy {winner} simply buying and holding.")
    print("Reminder: past results don't predict future results.\n")


def plot(df: pd.DataFrame, name: str, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(df.index, df["strategy_equity"], label="Strategy")
    ax.plot(df.index, df["buyhold_equity"], label="Buy & hold")
    ax.set_title(f"{name}: growth of $1")
    ax.set_ylabel("Value of $1")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"Chart saved to {path}")


# ---------- Main ----------

def main() -> None:
    p = argparse.ArgumentParser(description="Moving-average crossover backtester")
    p.add_argument("ticker", nargs="?", default="SPY", help="Stock or ETF symbol (default SPY)")
    p.add_argument("--start", default="2015-01-01", help="Start date YYYY-MM-DD")
    p.add_argument("--end", default=None, help="End date YYYY-MM-DD (default today)")
    p.add_argument("--fast", type=int, default=50, help="Fast moving average, days")
    p.add_argument("--slow", type=int, default=200, help="Slow moving average, days")
    p.add_argument("--fee", type=float, default=0.001, help="Cost per trade as a fraction (0.001 = 0.1%%)")
    p.add_argument("--capital", type=float, default=1000, help="Starting money for the summary")
    p.add_argument("--plot", action="store_true", help="Save a chart as PNG")
    p.add_argument("--demo", action="store_true", help="Use fake prices (no internet)")
    args = p.parse_args()

    close = demo_prices() if args.demo else load_prices(args.ticker, args.start, args.end)
    name = close.name
    df = run_backtest(close, args.fast, args.slow, args.fee)
    report(df, name, args.fast, args.slow, args.fee, args.capital)
    if args.plot:
        plot(df, name, f"backtest_{name}.png")


if __name__ == "__main__":
    main()
