"""Fit on 2011-2020, then forecast 2021-2025 meeting-day moves.

Usage: python -m src.out_of_sample
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.analysis_data import CONTROLS, DICTIONARY, OUTCOMES, load_events, save_table
from src.config import settings

TONE = "d_tone_v1"
MODELS = {
    "0 historical mean": [],
    "1 controls": CONTROLS,
    "2 + dictionary": CONTROLS + DICTIONARY,
    "3 + LLM": CONTROLS + DICTIONARY + [TONE],
}


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cutoff = pd.Timestamp(settings()["sample"]["train_end"])
    return df[df["decision_date"] <= cutoff], df[df["decision_date"] > cutoff]


def forecast_errors(train: pd.DataFrame, test: pd.DataFrame, outcome: str, regressors: list[str]) -> np.ndarray:
    cols = [outcome] + regressors
    train, test = train[cols].dropna(), test[cols].dropna()
    if regressors:
        model = sm.OLS(train[outcome], sm.add_constant(train[regressors])).fit()
        predicted = model.predict(sm.add_constant(test[regressors], has_constant="add"))
    else:
        predicted = np.full(len(test), train[outcome].mean())
    return (test[outcome] - predicted).to_numpy()


def run() -> pd.DataFrame:
    train, test = split(load_events())
    rows = []
    for outcome, label in OUTCOMES.items():
        for name, regressors in MODELS.items():
            errors = forecast_errors(train, test, outcome, regressors)
            rows.append({"outcome": label, "model": name, "n_train": len(train), "n_test": len(errors),
                         "rmse": np.sqrt(np.mean(errors ** 2)), "mae": np.mean(np.abs(errors))})
    table = pd.DataFrame(rows)
    save_table(table, "out_of_sample")
    return table


if __name__ == "__main__":
    print(run().round(3).to_string(index=False))
