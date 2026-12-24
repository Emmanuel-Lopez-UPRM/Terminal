"""
Futures backtester: results in dollars, per contract, against your account size.

Strategies:
  ma   Moving-average crossover (trend following). Long when the fast average
       is above the slow one; flat (or short, with --short) otherwise.
  rsi  RSI mean reversion. Buy when RSI drops below --rsi-buy, sell when it
       rises above --rsi-exit. Long only.

Trades happen the day AFTER a signal (no peeking at the future), and every
contract pays a commission on entry and exit.

Setup (same folder as backtester.py):
    pip install pandas numpy yfinance

Examples:
    python futures_backtester.py                         # MES, moving average
    python futures_backtester.py --strategy rsi
    python futures_backtester.py --market MNQ --strategy ma --fast 20 --slow 50
    python futures_backtester.py --market MES --short --account 5000
    python futures_backtester.py --demo                  # fake prices, no internet

Caveats: Yahoo's continuous futures data stitches contracts together, so prices
can jump on roll dates. Daily data can't show what happens inside a day, where
leveraged losses can be larger. Educational only, not financial advice.
"""

import argparse

import numpy as np
import pandas as pd

from backtester import demo_prices, load_prices

# market: (Yahoo symbol for price history, dollars per 1.00 point move, description)
CONTRACTS = {
    "ES":  ("ES=F", 50,   "E-mini S&P 500"),
    "MES": ("ES=F", 5,    "Micro E-mini S&P 500"),
    "NQ":  ("NQ=F", 20,   "E-mini Nasdaq-100"),
    "MNQ": ("NQ=F", 2,    "Micro E-mini Nasdaq-100"),
    "GC":  ("GC=F", 100,  "Gold"),
    "MGC": ("GC=F", 10,   "Micro Gold"),
    "CL":  ("CL=F", 1000, "Crude Oil"),
    "MCL": ("CL=F", 100,  "Micro Crude Oil"),
}


# ---------- Signals (1 = long, 0 = flat, -1 = short) ----------

def ma_signal(close: pd.Series, fast: int, slow: int, allow_short: bool) -> pd.Series:
    if fast >= slow:
        raise SystemExit("--fast must be smaller than --slow")
    above = close.rolling(fast).mean() > close.rolling(slow).mean()
    signal = above.astype(int)
    if allow_short:
        signal = signal.replace(0, -1)
    signal[close.rolling(slow).mean().isna()] = 0  # no trading during warm-up
    return signal


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI, 0-100."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(100)


def rsi_signal(close: pd.Series, period: int, buy_level: float, exit_level: float) -> pd.Series:
    values = rsi(close, period)
    signal, holding = [], 0
    for i, r in enumerate(values):
        if i < period:  # warm-up
            signal.append(0)
            continue
        if not holding and r < buy_level:
            holding = 1
        elif holding and r > exit_level:
            holding = 0
        signal.append(holding)
    return pd.Series(signal, index=close.index)


# ---------- Backtest ----------

def run(close: pd.Series, signal: pd.Series, point_value: float, contracts: int,
        commission: float, account: float) -> tuple[pd.DataFrame, list[dict], pd.Timestamp | None]:
    df = pd.DataFrame({"close": close, "signal": signal})
    df["position"] = df["signal"].shift(1).fillna(0) * contracts   # act next day
    move = df["close"].diff().fillna(0)
    traded = df["position"].diff().abs().fillna(df["position"].abs())
    df["pnl"] = df["position"].shift(1).fillna(0) * move * point_value - traded * commission
    df["equity"] = account + df["pnl"].cumsum()

    # Account blown: stop trading from that day on
    blown_at = None
    broke = df.index[df["equity"] <= 0]
    if len(broke):
        blown_at = broke[0]
        after = df.index > blown_at
        df.loc[after, ["pnl", "position"]] = 0
        df["equity"] = account + df["pnl"].cumsum()

    # Buy-and-hold comparison: long the same number of contracts the whole time
    df["hold_equity"] = account + (move * point_value * contracts).cumsum() - commission * contracts

    # Individual trades, for win rate
    trades, entry_i, entry_pos = [], None, 0
    pos = df["position"].to_numpy()
    for i in range(1, len(df)):
        if pos[i] != pos[i - 1]:
            if entry_i is not None:  # close the open trade
                pnl = df["pnl"].iloc[entry_i:i + 1].sum()
                trades.append({"entry": df.index[entry_i], "exit": df.index[i],
                               "side": "long" if entry_pos > 0 else "short", "pnl": pnl})
                entry_i = None
            if pos[i] != 0:
                entry_i, entry_pos = i, pos[i]
    if entry_i is not None:  # still open at the end
        trades.append({"entry": df.index[entry_i], "exit": df.index[-1],
                       "side": "long" if entry_pos > 0 else "short",
                       "pnl": df["pnl"].iloc[entry_i:].sum(), "open": True})
    return df, trades, blown_at


def max_drawdown(equity: pd.Series) -> tuple[float, float]:
    peak = equity.cummax()
    dd = equity - peak
    i = dd.idxmin()
    return dd.min(), (dd.min() / peak[i]) if peak[i] > 0 else -1.0


def money(x: float) -> str:
    return f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"


def report(df, trades, blown_at, market, strategy_desc, contracts, commission, account):
    symbol, point_value, desc = CONTRACTS[market]
    net = df["equity"].iloc[-1] - account
    hold_net = df["hold_equity"].iloc[-1] - account
    dd, dd_pct = max_drawdown(df["equity"])
    hold_dd, hold_dd_pct = max_drawdown(df["hold_equity"])

    print(f"\n{market} ({desc}), ${point_value:,} per point x {contracts} contract(s)")
    print(f"{df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}   Account: {money(account)}   "
          f"Commission: ${commission:.2f} per contract per side")
    print(f"Strategy: {strategy_desc}\n")

    print(f"{'':26}{'Strategy':>14}{'Buy & hold':>14}")
    print(f"{'Net profit':26}{money(net):>14}{money(hold_net):>14}")
    print(f"{'Return on account':26}{net / account:>+14.0%}{hold_net / account:>+14.0%}")
    print(f"{'Worst drawdown':26}{money(dd):>14}{money(hold_dd):>14}")
    print(f"{'  as % of account peak':26}{dd_pct:>14.0%}{hold_dd_pct:>14.0%}")
    print(f"{'Worst single day':26}{money(df['pnl'].min()):>14}")

    if trades:
        pnls = np.array([t["pnl"] for t in trades])
        wins, losses = pnls[pnls > 0], pnls[pnls <= 0]
        pf = wins.sum() / abs(losses.sum()) if losses.sum() != 0 else float("inf")
        print(f"\nTrades: {len(trades)}   Win rate: {len(wins) / len(trades):.0%}   "
              f"Avg win: {money(wins.mean()) if len(wins) else '-'}   "
              f"Avg loss: {money(losses.mean()) if len(losses) else '-'}   "
              f"Profit factor: {pf:.2f}")
        print(f"Time in the market: {(df['position'] != 0).mean():.0%}")
    else:
        print("\nNo trades with these settings.")

    if blown_at is not None:
        print(f"\n⚠ ACCOUNT BLOWN on {blown_at:%Y-%m-%d}: losses wiped out the full {money(account)}.")
    if df["hold_equity"].min() <= 0:
        print(f"⚠ Buy & hold would also have blown the account (it went below $0), "
              f"so its numbers past that point are only for comparison.")
    if dd_pct < -0.5:
        print("⚠ Drawdown over 50% of the account. Most traders would have quit or been "
              "margin-called here. Try a bigger account or fewer contracts.")

    verdict = "beat" if net > hold_net else "did NOT beat"
    print(f"\nResult: the strategy {verdict} holding {contracts} contract(s) long.")
    print("Reminder: past results don't predict future results.\n")


# ---------- Main ----------

def main() -> None:
    p = argparse.ArgumentParser(description="Futures backtester (dollars per contract)")
    p.add_argument("--market", default="MES", choices=CONTRACTS, help="Contract (default MES)")
    p.add_argument("--strategy", default="ma", choices=["ma", "rsi"])
    p.add_argument("--start", default="2015-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--contracts", type=int, default=1)
    p.add_argument("--account", type=float, default=10_000, help="Starting account in dollars")
    p.add_argument("--commission", type=float, default=1.25,
                   help="Dollars per contract per side (micros are often around $0.50-$1.50)")
    p.add_argument("--fast", type=int, default=50)
    p.add_argument("--slow", type=int, default=200)
    p.add_argument("--short", action="store_true", help="MA strategy: go short instead of flat")
    p.add_argument("--rsi-period", type=int, default=14)
    p.add_argument("--rsi-buy", type=float, default=30)
    p.add_argument("--rsi-exit", type=float, default=55)
    p.add_argument("--demo", action="store_true", help="Fake prices (no internet)")
    p.add_argument("--trades", action="store_true", help="Print every trade")
    args = p.parse_args()

    symbol, point_value, _ = CONTRACTS[args.market]
    if args.demo:
        close = demo_prices() * 40  # roughly index-futures-sized prices
        close.name = "DEMO"
    else:
        close = load_prices(symbol, args.start, args.end)

    if args.strategy == "ma":
        signal = ma_signal(close, args.fast, args.slow, args.short)
        desc = f"{args.fast}/{args.slow}-day moving-average crossover, " + \
               ("long/short" if args.short else "long/flat")
    else:
        signal = rsi_signal(close, args.rsi_period, args.rsi_buy, args.rsi_exit)
        desc = f"RSI({args.rsi_period}) buy below {args.rsi_buy:g}, exit above {args.rsi_exit:g}"

    df, trades, blown_at = run(close, signal, point_value, args.contracts,
                               args.commission, args.account)
    report(df, trades, blown_at, args.market, desc, args.contracts, args.commission, args.account)

    if args.trades and trades:
        print(f"{'Entry':12}{'Exit':12}{'Side':7}{'P&L':>10}")
        for t in trades:
            flag = "  (open)" if t.get("open") else ""
            print(f"{t['entry']:%Y-%m-%d}  {t['exit']:%Y-%m-%d}  {t['side']:7}{money(t['pnl']):>10}{flag}")


if __name__ == "__main__":
    main()
