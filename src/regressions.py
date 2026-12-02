"""Staged regressions, event comparison, placebo test, and robustness checks.

Usage: python -m src.regressions
"""
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from src.analysis_data import CONTROLS, DICTIONARY, OUTCOMES, load_events, save_table, shift_group

MAIN_TONE = "d_tone_v1"


def fit(df: pd.DataFrame, outcome: str, regressors: list[str]):
    data = df[[outcome] + regressors].dropna()
    model = sm.OLS(data[outcome], sm.add_constant(data[regressors])).fit(cov_type="HC1")
    return model


def staged_models(tone: str) -> dict[str, list[str]]:
    return {
        "1 controls": CONTROLS,
        "2 + dictionary": CONTROLS + DICTIONARY,
        "3 + LLM": CONTROLS + DICTIONARY + [tone],
    }


def model_rows(df: pd.DataFrame, tone: str, sample: str) -> list[dict]:
    rows = []
    for outcome in OUTCOMES:
        for name, regressors in staged_models(tone).items():
            model = fit(df, outcome, regressors)
            row = {"sample": sample, "outcome": outcome, "model": name, "n": int(model.nobs),
                   "adj_r2": model.rsquared_adj}
            for var in ["d_target_bp", "d_lm_net_tone_pct", "d_keyword_balance", tone]:
                if var in model.params:
                    label = "llm_tone" if var == tone else var
                    row[f"{label}_coef"] = model.params[var]
                    row[f"{label}_t"] = model.tvalues[var]
                    row[f"{label}_p"] = model.pvalues[var]
            rows.append(row)
    return rows


def event_comparison(df: pd.DataFrame, tone: str) -> pd.DataFrame:
    """Average market moves after hawkish, unchanged, and dovish tone shifts."""
    groups = shift_group(df[tone])
    cols = ["d2y_bp", "d10y_bp", "spy_day_pct", "spy_next5_pct"]
    summary = df.groupby(groups)[cols].agg(["mean", "count"])
    summary.columns = [f"{c}_{s}" for c, s in summary.columns]
    tests = {}
    hawkish = groups == "hawkish"
    for col in cols:
        a, b = df.loc[hawkish, col].dropna(), df.loc[~hawkish & groups.notna(), col].dropna()
        tests[col] = stats.ttest_ind(a, b, equal_var=False).pvalue if len(a) > 1 and len(b) > 1 else float("nan")
    summary.loc["p-value: hawkish vs rest"] = {f"{c}_mean": p for c, p in tests.items()}
    return summary


def placebo(df: pd.DataFrame, tone: str) -> pd.DataFrame:
    """Tone should not explain moves on the day BEFORE the statement.

    Uses only the rate change and tone as regressors, because the usual market
    controls overlap with the pre-meeting day.
    """
    rows = []
    for pre, actual in [("pre_d2y_bp", "d2y_bp"), ("pre_d10y_bp", "d10y_bp"), ("pre_spy_pct", "spy_day_pct")]:
        for outcome, window in [(actual, "meeting day"), (pre, "day before (placebo)")]:
            model = fit(df, outcome, ["d_target_bp", tone])
            rows.append({"outcome": OUTCOMES[actual], "window": window, "n": int(model.nobs),
                         "llm_tone_coef": model.params[tone], "llm_tone_t": model.tvalues[tone],
                         "llm_tone_p": model.pvalues[tone]})
    return pd.DataFrame(rows)


def summary_stats(df: pd.DataFrame) -> pd.DataFrame:
    cols = list(OUTCOMES) + ["spy_next5_pct"] + CONTROLS + DICTIONARY + [
        c for c in df.columns if c.startswith("tone_") or c.startswith("d_tone_")]
    return df[cols].describe().T[["count", "mean", "std", "min", "max"]]


def run() -> dict:
    df = load_events()
    results = {}
    results["summary"] = summary_stats(df)
    save_table(results["summary"], "summary_statistics", index=True)

    rows = model_rows(df, MAIN_TONE, "main (v1)")
    if "d_tone_v2" in df:
        rows += [r for r in model_rows(df, "d_tone_v2", "reworded prompt (v2)") if r["model"] == "3 + LLM"]
    no_april = df[df["decision_date"] != pd.Timestamp("2020-04-29")]
    rows += [r for r in model_rows(no_april, MAIN_TONE, "drop April 2020") if r["model"] == "3 + LLM"]
    results["regressions"] = pd.DataFrame(rows)
    save_table(results["regressions"], "regressions")

    results["events"] = event_comparison(df, MAIN_TONE)
    save_table(results["events"], "event_comparison", index=True)
    results["placebo"] = placebo(df, MAIN_TONE)
    save_table(results["placebo"], "placebo")
    results["data"] = df
    return results


if __name__ == "__main__":
    out = run()
    cols = ["sample", "outcome", "model", "n", "adj_r2", "llm_tone_coef", "llm_tone_t", "llm_tone_p"]
    print(out["regressions"][cols].round(3).to_string(index=False))
    print(out["events"].round(2).to_string())
    print(out["placebo"].round(3).to_string(index=False))
