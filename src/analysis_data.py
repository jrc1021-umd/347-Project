"""Load the event dataset and add the extra columns the analysis needs.

Timing rules (same as build_dataset.py):
- Meeting-day outcomes run from close(t-1) to close(t).
- Placebo outcomes run from close(t-2) to close(t-1), the day before the
  statement, so tone should not explain them.
- Tone changes compare each statement with the one before it, using the
  reference rows (Dec 2010 and Mar 15, 2020) for the first change.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PROCESSED, RAW, ROOT

TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"

CONTROLS = ["d_target_bp", "vix_prior", "spy_prior5_ret", "d2y_prior5_bp"]
DICTIONARY = ["d_lm_net_tone_pct", "d_keyword_balance"]
OUTCOMES = {
    "d2y_bp": "2-year yield change (bp)",
    "d10y_bp": "10-year yield change (bp)",
    "spy_day_pct": "SPY meeting-day return (%)",
}
# Score files: (label, prompt_id, run)
SCORE_VERSIONS = [("v1", "tone_v1", 1), ("v1_run2", "tone_v1", 2), ("v2", "tone_v2", 1)]


def score_file(prompt_id: str, run: int) -> Path:
    return PROCESSED / f"llm_scores_{prompt_id}_run{run}.csv"


def tone_changes(prompt_id: str, run: int) -> pd.DataFrame | None:
    """Score and change from the prior statement, or None if the file is missing."""
    path = score_file(prompt_id, run)
    if not path.exists():
        return None
    scores = pd.read_csv(path, dtype={"decision_date": str}).sort_values("decision_date")
    return pd.DataFrame({
        "decision_date": scores["decision_date"].values,
        "tone": scores["score"].values,
        "d_tone": scores["score"].diff().values,
    })


def load_market() -> tuple[pd.Series, pd.DataFrame]:
    spy = pd.read_csv(RAW / "spy.csv", index_col="date", parse_dates=True).iloc[:, 0].sort_index()
    fred = pd.read_csv(RAW / "fred.csv", index_col="date", parse_dates=True).sort_index()
    return spy, fred


def aligned_fred(spy: pd.Series, fred: pd.DataFrame) -> pd.DataFrame:
    """FRED on SPY trading days, carrying a yield over one bond-market holiday."""
    calendar = spy.index
    return fred.reindex(calendar.union(fred.index)).sort_index().ffill(limit=1).reindex(calendar)


def placebo_outcomes(dates: pd.Series, spy: pd.Series, fred: pd.DataFrame) -> pd.DataFrame:
    """Market moves on the trading day before each meeting: close(t-2) to close(t-1)."""
    aligned = aligned_fred(spy, fred)
    rows = []
    for date in pd.to_datetime(dates):
        i = spy.index.get_loc(date)
        rows.append({
            "decision_date": date,
            "pre_d2y_bp": (aligned["DGS2"].iloc[i - 1] - aligned["DGS2"].iloc[i - 2]) * 100,
            "pre_d10y_bp": (aligned["DGS10"].iloc[i - 1] - aligned["DGS10"].iloc[i - 2]) * 100,
            "pre_spy_pct": (spy.iloc[i - 1] / spy.iloc[i - 2] - 1) * 100,
        })
    return pd.DataFrame(rows)


def load_events() -> pd.DataFrame:
    """One row per sample meeting, with every score version and placebo outcomes."""
    df = pd.read_csv(PROCESSED / "event_dataset.csv", parse_dates=["decision_date"])
    df = df.drop(columns=["llm_tone", "d_llm_tone", "llm_reason"], errors="ignore")
    df["spy_day_pct"] = df["spy_day_ret"] * 100
    df["spy_next5_pct"] = df["spy_next5_ret"] * 100
    df["d_lm_net_tone_pct"] = df["d_lm_net_tone"] * 100
    for label, prompt_id, run in SCORE_VERSIONS:
        changes = tone_changes(prompt_id, run)
        if changes is None:
            continue
        changes = changes.rename(columns={"tone": f"tone_{label}", "d_tone": f"d_tone_{label}"})
        changes["decision_date"] = pd.to_datetime(changes["decision_date"])
        df = df.merge(changes, on="decision_date", how="left")
    spy, fred = load_market()
    df = df.merge(placebo_outcomes(df["decision_date"], spy, fred), on="decision_date")
    return df.sort_values("decision_date").reset_index(drop=True)


def shift_group(d_tone: pd.Series) -> pd.Series:
    """Hawkish shift is d_tone > 0, as the team decided on Nov 9."""
    return pd.Series(
        np.select([d_tone > 0, d_tone < 0], ["hawkish", "dovish"], default="no change"),
        index=d_tone.index,
    ).where(d_tone.notna())


def save_table(df: pd.DataFrame, name: str, index: bool = False) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / f"{name}.csv", index=index, float_format="%.4f")
