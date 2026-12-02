"""Timing and calculation checks for the analysis scripts."""
import numpy as np
import pandas as pd
import pytest

from src import backtest, validation
from src.analysis_data import placebo_outcomes, shift_group

DAYS = pd.bdate_range("2023-01-02", periods=20)


def test_cash_days_start_after_signal_day():
    in_cash = backtest.cash_days(DAYS, [DAYS[5]], hold=5)
    assert not in_cash.iloc[5]  # meeting-day return is still earned in SPY
    assert in_cash.iloc[6:11].all()
    assert not in_cash.iloc[11]
    assert in_cash.sum() == 5


def test_overlapping_signals_do_not_double_count():
    in_cash = backtest.cash_days(DAYS, [DAYS[5], DAYS[7]], hold=5)
    assert in_cash.sum() == 7


def test_strategy_earns_cash_and_pays_costs():
    spy = pd.Series(100 * 1.01 ** np.arange(20), index=DAYS)
    cash = pd.Series(0.0001, index=DAYS)
    in_cash = backtest.cash_days(DAYS, [DAYS[5]], hold=5)
    ret = backtest.strategy_returns(spy, cash, in_cash, cost_bp=5)
    assert ret.iloc[5] == pytest.approx(0.01)
    assert ret.iloc[6] == pytest.approx(0.0001 - 0.0005)  # switch to cash
    assert ret.iloc[8] == pytest.approx(0.0001)
    assert ret.iloc[11] == pytest.approx(0.01 - 0.0005)  # switch back to SPY


def test_placebo_uses_day_before_meeting():
    spy = pd.Series(100 * 1.01 ** np.arange(20), index=DAYS)
    fred = pd.DataFrame({"DGS2": np.arange(20) * 0.01, "DGS10": np.arange(20) * 0.02}, index=DAYS)
    fred.iloc[10:, 0] += 5  # a jump on the meeting day must not appear in the placebo
    row = placebo_outcomes(pd.Series([DAYS[10]]), spy, fred).iloc[0]
    assert row["pre_d2y_bp"] == pytest.approx(1)
    assert row["pre_d10y_bp"] == pytest.approx(2)
    assert row["pre_spy_pct"] == pytest.approx(1)


def test_shift_groups():
    groups = shift_group(pd.Series([1.0, 0.0, -2.0, np.nan]))
    assert groups.tolist()[:3] == ["hawkish", "no change", "dovish"]
    assert pd.isna(groups.iloc[3])


def test_agreement_metrics():
    result = validation.agreement(pd.Series([-2, 0, 1, np.nan]), pd.Series([-1, 0, 2, 1]))
    assert result["n"] == 3
    assert result["exact_match"] == pytest.approx(1 / 3)
    assert result["within_1"] == pytest.approx(1)
    assert result["mean_difference"] == pytest.approx(2 / 3)
