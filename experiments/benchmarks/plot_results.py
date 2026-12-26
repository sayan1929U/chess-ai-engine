"""Draw the README charts from the saved results (needs matplotlib: pip install matplotlib).

  docs/images/elo_ladder.png   Elo of every phase with its error bar (from run_ladder.py)
  docs/images/eval_quality.png how well each evaluator predicts game results (validation loss)

Usage:
    python experiments/benchmarks/plot_results.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from run_tuning import fit_k, load_validation, mse, white_scores  # noqa: E402

from chess_ai.evaluation.material import MaterialEvaluator  # noqa: E402
from chess_ai.evaluation.pst import PSTEvaluator  # noqa: E402
from chess_ai.evaluation.tapered import TaperedEvaluator, TunedEvaluator  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
IMAGES = ROOT / "docs" / "images"
BLUE, GREY, RED = "#2a6fdb", "#8a8f98", "#d0453b"


def style(ax) -> None:  # type: ignore[no-untyped-def]
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)


def elo_chart() -> bool:
    path = ROOT / "experiments" / "results" / "elo_ladder.json"
    if not path.exists():
        print("no elo_ladder.json yet (run run_ladder.py); skipping the Elo chart")
        return False
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    names = list(data["ratings"])
    elo = [data["ratings"][n][0] for n in names]
    err = [data["ratings"][n][1] for n in names]
    colors = [RED if e < elo[i - 1] - 50 else BLUE for i, e in enumerate(elo)] if elo else []
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=160)
    ax.bar(names, elo, yerr=err, color=colors, capsize=4, width=0.6)
    ax.axhline(0, color=GREY, linewidth=0.8)
    ax.set_ylabel("Elo relative to Phase 1")
    ax.set_title("Strength per phase (error bars add up along the chain)", fontsize=11)
    games = data["settings"]["games_per_pair"]
    ax.text(0.99, 0.02, f"{games} games per pair, {data['settings']['movetime']:g} s per move",
            transform=ax.transAxes, ha="right", fontsize=8, color=GREY)  # fmt: skip
    style(ax)
    fig.tight_layout()
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "elo_ladder.png")
    return True


def quality_chart() -> bool:
    data = ROOT / "data" / "texel_positions.csv"
    if not data.exists():
        return False
    boards, results = load_validation(data)
    evaluators = [
        ("material", MaterialEvaluator()),
        ("PST", PSTEvaluator()),
        ("tapered\nhand-set", TaperedEvaluator()),
        ("tapered\ntuned", TunedEvaluator()),
    ]
    try:
        from chess_ai.evaluation.neural import NeuralEvaluator

        evaluators.append(("neural\nnetwork", NeuralEvaluator()))
    except (ImportError, FileNotFoundError):
        pass
    losses = []
    for _, evaluator in evaluators:
        scores = white_scores(evaluator, boards)
        losses.append(mse(scores, results, fit_k(scores, results)))
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=160)
    ax.bar([n for n, _ in evaluators], losses, color=BLUE, width=0.6)
    ax.set_ylim(min(losses) - 0.004, max(losses) + 0.002)
    ax.set_ylabel("validation loss (lower is better)")
    ax.set_title("How well each evaluator predicts the game result", fontsize=11)
    for i, v in enumerate(losses):
        ax.text(i, v + 0.0002, f"{v:.4f}", ha="center", fontsize=8)
    ax.text(0.01, 0.97, "y-axis starts above zero to show the small differences",
            transform=ax.transAxes, ha="left", va="top", fontsize=8, color=GREY)  # fmt: skip
    style(ax)
    fig.tight_layout()
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "eval_quality.png")
    return True


def main() -> None:
    made = [elo_chart(), quality_chart()]
    print(f"charts written to {IMAGES}" if any(made) else "nothing to draw")
    sys.exit(0 if any(made) else 1)


if __name__ == "__main__":
    main()
