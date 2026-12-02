"""SPY investment rule from the proposal.

Rule: hold SPY. After a hawkish tone shift (d_tone > 0), sell at the meeting-day
close and hold cash for the next 5 trading days, then buy SPY back.
The statement is public before the close, so trading at that close uses no
future information. Cash earns the prior day's federal funds target rate.

Usage: python -m src.backtest
"""
import numpy as np
import pandas as pd

from src.analysis_data import aligned_fred, load_events, load_market, save_table
from src.config import settings

HOLD_DAYS = 5
COST_BP = 5  # per trade, each way
TRADING_DAYS = 252


def cash_days(calendar: pd.DatetimeIndex, signal_dates: list[pd.Timestamp], hold: int = HOLD_DAYS) -> pd.Series:
    """True for trading days whose return is earned in cash: days t+1 to t+hold."""
    out = pd.Series(False, index=calendar)
    for date in signal_dates:
        i = calendar.get_loc(date)
        out.iloc[i + 1 : i + 1 + hold] = True
    return out


def strategy_returns(spy: pd.Series, cash_rate: pd.Series, in_cash: pd.Series, cost_bp: float = COST_BP) -> pd.Series:
    """Daily returns. Each switch in or out of SPY pays cost_bp, charged on the day it takes effect."""
    spy_ret = spy.pct_change()
    ret = spy_ret.where(~in_cash, cash_rate)
    switches = in_cash.astype(int).diff().abs().fillna(0)
    return ret - switches * cost_bp / 10_000


def metrics(ret: pd.Series, cash_rate: pd.Series) -> dict:
    ret = ret.dropna()
    wealth = (1 + ret).cumprod()
    years = len(ret) / TRADING_DAYS
    excess = ret - cash_rate.reindex(ret.index)
    return {
        "total_return": wealth.iloc[-1] - 1,
        "annual_return": wealth.iloc[-1] ** (1 / years) - 1,
        "annual_volatility": ret.std() * np.sqrt(TRADING_DAYS),
        "sharpe": excess.mean() / excess.std() * np.sqrt(TRADING_DAYS),
        "max_drawdown": (wealth / wealth.cummax() - 1).min(),
    }


def run() -> dict:
    events = load_events()
    spy, fred = load_market()
    cfg = settings()["sample"]
    start, end = pd.Timestamp(cfg["start"]), pd.Timestamp(cfg["end"])
    cash_rate = aligned_fred(spy, fred)["DFEDTARU"].shift(1) / 100 / TRADING_DAYS

    window = spy.index[(spy.index >= start) & (spy.index <= end)]
    curves, rows = {}, []
    buy_hold = spy.pct_change().reindex(window)
    curves["Buy and hold SPY"] = buy_hold
    rows.append({"strategy": "Buy and hold SPY", "cash_periods": 0, **metrics(buy_hold, cash_rate)})
    for label in [c for c in ["d_tone_v1", "d_tone_v2"] if c in events]:
        signals = events.loc[events[label] > 0, "decision_date"].tolist()
        in_cash = cash_days(spy.index, signals)
        ret = strategy_returns(spy, cash_rate, in_cash).reindex(window)
        name = f"Tone rule ({label.replace('d_tone_', '')})"
        curves[name] = ret
        rows.append({"strategy": name, "cash_periods": len(signals), **metrics(ret, cash_rate)})
    table = pd.DataFrame(rows)
    save_table(table, "backtest")
    return {"table": table, "curves": pd.DataFrame(curves)}


if __name__ == "__main__":
    print(run()["table"].round(4).to_string(index=False))
