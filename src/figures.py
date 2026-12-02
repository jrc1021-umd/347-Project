"""Make the figures for the slides and report.

Usage: python -m src.figures
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.analysis_data import FIGURES, aligned_fred, load_events, load_market

plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY = "#2b6cb0", "#dd6b20", "#718096"


def save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)


def tone_over_time(events, fred_target) -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.step(events["decision_date"], events["tone_v1"], where="post", color=BLUE, label="LLM tone (v1)")
    if "tone_v2" in events:
        ax.plot(events["decision_date"], events["tone_v2"], "o", color=ORANGE, ms=3, alpha=0.7, label="LLM tone (v2)")
    ax.set_ylabel("Tone score (-2 dovish to +2 hawkish)")
    ax.set_ylim(-2.5, 2.5)
    right = ax.twinx()
    right.plot(fred_target.index, fred_target.values, color=GREY, lw=1.2, label="Fed funds target (upper)")
    right.set_ylabel("Fed funds target (%)")
    right.spines["right"].set_visible(True)
    lines = ax.get_legend_handles_labels()[0] + right.get_legend_handles_labels()[0]
    ax.legend(lines, [l.get_label() for l in lines], loc="upper left", frameon=False)
    ax.set_title("LLM tone scores and the federal funds rate, 2011-2025")
    save(fig, "tone_over_time")


def tone_vs_yields(events) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    rng = np.random.default_rng(0)
    x = events["d_tone_v1"] + rng.uniform(-0.12, 0.12, len(events))
    axes[0].scatter(x, events["d2y_bp"], s=14, color=BLUE, alpha=0.7)
    axes[0].set_xlabel("Change in LLM tone (v1), jittered")
    axes[0].set_ylabel("2-year yield change on meeting day (bp)")
    axes[1].scatter(events["d_lm_net_tone_pct"], events["d2y_bp"], s=14, color=GREY, alpha=0.7)
    axes[1].set_xlabel("Change in dictionary net tone (pp)")
    for ax in axes:
        ax.axhline(0, color="black", lw=0.5)
    fig.suptitle("Tone changes vs. 2-year yield moves")
    save(fig, "tone_vs_2y_yield")


def cumulative_returns(curves) -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    colors = [GREY, BLUE, ORANGE]
    for (name, ret), color in zip(curves.items(), colors):
        ax.plot((1 + ret.fillna(0)).cumprod(), label=name, color=color, lw=1.3)
    ax.set_ylabel("Growth of $1")
    ax.set_title("SPY tone rule vs. buy and hold (5 bp per trade)")
    ax.legend(frameon=False)
    save(fig, "cumulative_returns")


def llm_vs_hand(scored) -> None:
    scorers = [c for c in scored.columns if c not in ("decision_date", "v1", "v1_run2", "v2", "hand_average")]
    if not scorers:
        return
    df = scored.sort_values("decision_date").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(df))
    for scorer, marker in zip(scorers, ["s", "D"]):
        ax.plot(x, df[scorer], marker, color="black", ms=6, mfc="white", label=f"Hand score ({scorer})")
    ax.plot(x, df["v1"], "o", color=BLUE, ms=6, label="LLM v1")
    if "v2" in df:
        ax.plot(x, df["v2"], "^", color=ORANGE, ms=6, label="LLM v2")
    ax.set_xticks(x, df["decision_date"].str[:7], rotation=60, fontsize=8)
    ax.set_yticks([-2, -1, 0, 1, 2])
    ax.set_ylabel("Tone (-2 dovish to +2 hawkish)")
    ax.set_title("LLM scores vs. hand scores on the validation statements")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    save(fig, "llm_vs_hand_scores")


def run(curves=None, scored=None) -> None:
    events = load_events()
    spy, fred = load_market()
    target = fred["DFEDTARU"].dropna()
    target = target[(target.index >= "2011-01-01") & (target.index <= "2025-12-31")]
    tone_over_time(events, target)
    tone_vs_yields(events)
    if curves is not None:
        cumulative_returns(curves)
    if scored is not None:
        llm_vs_hand(scored)


if __name__ == "__main__":
    from src import backtest, validation

    run(backtest.run()["curves"], validation.run()["scored"])
    print(f"figures saved to {FIGURES}")
