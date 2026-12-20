"""Neural evaluator report (Phase 6): how well does it predict results, and what does it cost?

Part 1 scores the validation positions (games never used for training) with every evaluator and
compares the win probability they imply with the real result (mean squared error, K fitted per
evaluator, lower is better), exactly as run_tuning.py does. Part 2 times one evaluation.

Gates (deterministic):
  1. the network beats the "always 0.5" baseline and material-only evaluation;
  2. it is within --tolerance of the hand-tuned evaluator (it was trained to imitate that one, so
     "about as good" is the expected result, not "better");
  3. mirrored positions get the same score (colour symmetry);
  4. a queen up is worth more than 300 centipawns.

Usage:
    python experiments/benchmarks/run_neural.py
    python experiments/benchmarks/run_neural.py --tolerance 0.002

Exit code 1 if a gate fails. Needs numpy and models/value_net.npz.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import chess
from run_tuning import fit_k, load_validation, mse, white_scores

from chess_ai.evaluation.base import Evaluator
from chess_ai.evaluation.material import MaterialEvaluator
from chess_ai.evaluation.neural import MODEL_FILE, NeuralEvaluator
from chess_ai.evaluation.pst import PSTEvaluator
from chess_ai.evaluation.tapered import TaperedEvaluator, TunedEvaluator

ROOT = Path(__file__).resolve().parents[2]


def microseconds(evaluator: Evaluator, boards: list[chess.Board], repeat: int = 20) -> float:
    start = time.perf_counter()
    for _ in range(repeat):
        for board in boards:
            evaluator.evaluate(board)
    return (time.perf_counter() - start) / (repeat * len(boards)) * 1e6


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=ROOT / "data/texel_positions.csv")
    parser.add_argument("--tolerance", type=float, default=0.002)
    args = parser.parse_args()
    if not MODEL_FILE.exists():
        sys.exit(f"{MODEL_FILE} not found; run experiments/training/train_value_net.py")

    boards, results = load_validation(args.data)
    baseline = mse([0.0] * len(results), results, 0.01)
    print(f"{len(boards)} validation positions; always-0.5 baseline loss {baseline:.5f}\n")
    evaluators: list[tuple[str, Evaluator]] = [
        ("material", MaterialEvaluator()),
        ("PST (Phase 2)", PSTEvaluator()),
        ("tapered, hand-set", TaperedEvaluator()),
        ("tapered, tuned", TunedEvaluator()),
        ("neural network", NeuralEvaluator()),
    ]
    losses: dict[str, float] = {}
    sample = boards[:150]
    print(f"{'evaluator':<22}{'loss':>9}{'vs baseline':>13}{'us / eval':>11}")
    for name, evaluator in evaluators:
        scores = white_scores(evaluator, boards)
        losses[name] = mse(scores, results, fit_k(scores, results))
        cost = microseconds(evaluator, sample)
        print(f"{name:<22}{losses[name]:>9.5f}{1 - losses[name] / baseline:>12.1%}{cost:>11.1f}")

    net = NeuralEvaluator()
    symmetric = all(net.evaluate(b) == net.evaluate(b.mirror()) for b in boards[:200])
    queen_up = net.evaluate(chess.Board("4k3/8/8/8/8/8/8/3QK3 w - - 0 1"))
    gap = losses["neural network"] - losses["tapered, tuned"]
    checks = [
        (
            "network beats the baseline and material",
            losses["neural network"] < min(baseline, losses["material"]),
        ),
        (
            f"network within {args.tolerance} of the tuned evaluator (gap {gap:+.5f})",
            gap <= args.tolerance,
        ),
        ("mirrored positions score the same", symmetric),
        (f"a queen up is worth > 300 cp (got {queen_up})", queen_up > 300),
    ]
    print()
    ok = True
    for text, good in checks:
        print(f"gate: {text}: {'yes' if good else 'NO'}")
        ok &= good
    print("\nPASS" if ok else "\nFAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
