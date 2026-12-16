"""Evaluation quality (Phase 4): which evaluator best predicts who wins the game?

Every evaluator scores the validation positions (games the tuner never saw). A score is turned
into a win probability with p = 1 / (1 + exp(-K * score)), K fitted separately per evaluator
so the scale does not matter, and compared with the real result by mean squared error. Lower
is better; always predicting a draw (p = 0.5) scores the "no knowledge" baseline.

Gates (all deterministic, no search involved):
  1. every evaluator beats the "always 0.5" baseline;
  2. tapered (hand-set weights) beats PST, PST beats material;
  3. tuned beats tapered with hand-set weights on the validation positions.

Usage:
    python experiments/benchmarks/run_tuning.py
    python experiments/benchmarks/run_tuning.py --data data/texel_positions.csv

Exit code 1 if a gate fails. Needs no numpy.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import chess

from chess_ai.evaluation.base import Evaluator
from chess_ai.evaluation.material import MaterialEvaluator
from chess_ai.evaluation.pst import PSTEvaluator
from chess_ai.evaluation.tapered import TaperedEvaluator, TunedEvaluator

ROOT = Path(__file__).resolve().parents[2]


def mse(scores: list[float], results: list[float], k: float) -> float:
    total = 0.0
    for s, y in zip(scores, results, strict=True):
        p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, k * s))))
        total += (p - y) ** 2
    return total / len(scores)


def fit_k(scores: list[float], results: list[float]) -> float:
    lo, hi = 1e-5, 0.05
    for _ in range(40):
        a, b = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if mse(scores, results, a) < mse(scores, results, b):
            hi = b
        else:
            lo = a
    return (lo + hi) / 2


def load_validation(path: Path, every: int = 5) -> tuple[list[chess.Board], list[float]]:
    boards: list[chess.Board] = []
    results: list[float] = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if int(row["game"]) % every == 0:
                boards.append(chess.Board(row["fen"]))
                results.append(float(row["result"]))
    return boards, results


def white_scores(evaluator: Evaluator, boards: list[chess.Board]) -> list[float]:
    return [float(evaluator.evaluate(b) * (1 if b.turn == chess.WHITE else -1)) for b in boards]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=ROOT / "data/texel_positions.csv")
    args = parser.parse_args()
    if not args.data.exists():
        sys.exit(f"{args.data} not found")

    boards, results = load_validation(args.data)
    baseline = mse([0.0] * len(results), results, 0.01)
    print(f"{len(boards)} validation positions; always-0.5 baseline loss {baseline:.5f}\n")
    evaluators: list[tuple[str, Evaluator]] = [
        ("material", MaterialEvaluator()),
        ("PST (Phase 2)", PSTEvaluator()),
        ("tapered, hand-set", TaperedEvaluator()),
        ("tapered, tuned", TunedEvaluator()),
    ]
    losses: dict[str, float] = {}
    print(f"{'evaluator':<22}{'K':>10}{'loss':>10}{'vs baseline':>13}")
    for name, evaluator in evaluators:
        scores = white_scores(evaluator, boards)
        k = fit_k(scores, results)
        losses[name] = mse(scores, results, k)
        print(f"{name:<22}{k:>10.5f}{losses[name]:>10.5f}{1 - losses[name] / baseline:>12.1%}")

    ok = True
    checks = [
        ("every evaluator beats the baseline", all(v < baseline for v in losses.values())),
        (
            "tapered (hand-set) < PST < material",
            losses["tapered, hand-set"] < losses["PST (Phase 2)"] < losses["material"],
        ),
        ("tuned < tapered (hand-set)", losses["tapered, tuned"] < losses["tapered, hand-set"]),
    ]
    print()
    for text, good in checks:
        print(f"gate: {text}: {'yes' if good else 'NO'}")
        ok &= good
    print("\nPASS" if ok else "\nFAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
