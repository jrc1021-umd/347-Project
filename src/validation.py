"""Check the LLM scores against people, repeat runs, and the reworded prompt.

Hand-score files are docs/hand_scoring_<name>.csv, with the score in scorer_1.
"""
import numpy as np
import pandas as pd

from src.analysis_data import SCORE_VERSIONS, save_table, score_file
from src.config import ROOT


def load_hand_scores() -> pd.DataFrame:
    """Wide table: decision_date plus one column per hand-scorer."""
    merged = None
    for path in sorted((ROOT / "docs").glob("hand_scoring_*.csv")):
        name = path.stem.replace("hand_scoring_", "")
        df = pd.read_csv(path, dtype={"decision_date": str})
        df = df[["decision_date"]].assign(**{name: pd.to_numeric(df["scorer_1"], errors="coerce")})
        merged = df if merged is None else merged.merge(df, on="decision_date", how="outer")
    return merged if merged is not None else pd.DataFrame(columns=["decision_date"])


def load_llm_scores() -> pd.DataFrame:
    merged = None
    for label, prompt_id, run in SCORE_VERSIONS:
        path = score_file(prompt_id, run)
        if not path.exists():
            continue
        df = pd.read_csv(path, dtype={"decision_date": str})[["decision_date", "score"]]
        df = df.rename(columns={"score": label})
        merged = df if merged is None else merged.merge(df, on="decision_date", how="outer")
    return merged


def agreement(a: pd.Series, b: pd.Series) -> dict:
    """Agreement between two sets of scores on the same statements."""
    both = pd.concat([a, b], axis=1).dropna()
    x, y = both.iloc[:, 0], both.iloc[:, 1]
    corr = x.corr(y) if x.nunique() > 1 and y.nunique() > 1 else np.nan
    return {
        "n": len(both),
        "exact_match": (x == y).mean(),
        "within_1": ((x - y).abs() <= 1).mean(),
        "correlation": corr,
        "mean_difference": (y - x).mean(),
    }


def run() -> dict:
    hand = load_hand_scores()
    llm = load_llm_scores()
    scorers = [c for c in hand.columns if c != "decision_date"]
    versions = [c for c in llm.columns if c != "decision_date"]
    rows = []

    together = hand.merge(llm, on="decision_date", how="left")
    if len(scorers) > 1:
        together["hand_average"] = together[scorers].mean(axis=1)
    for scorer in scorers + (["hand_average"] if len(scorers) > 1 else []):
        for version in versions:
            rows.append({"comparison": f"{version} vs {scorer}", **agreement(together[scorer], together[version])})
    for i, first in enumerate(scorers):
        for second in scorers[i + 1 :]:
            rows.append({"comparison": f"{first} vs {second} (people)", **agreement(hand[first], hand[second])})
    if "v1_run2" in versions:
        rows.append({"comparison": "v1 run 1 vs v1 run 2 (all statements)", **agreement(llm["v1"], llm["v1_run2"])})
    if "v2" in versions:
        rows.append({"comparison": "v1 vs v2 prompt (all statements)", **agreement(llm["v1"], llm["v2"])})

    table = pd.DataFrame(rows)
    save_table(table, "validation_agreement")
    save_table(together, "validation_hand_vs_llm")

    distribution = pd.concat(
        {v: llm[v].value_counts().reindex([-2, -1, 0, 1, 2], fill_value=0) for v in versions}, axis=1
    )
    distribution.index.name = "score"
    save_table(distribution, "validation_score_distribution", index=True)
    return {"agreement": table, "distribution": distribution, "scored": together}


if __name__ == "__main__":
    result = run()
    print(result["agreement"].round(2).to_string(index=False))
    print(result["distribution"].to_string())
