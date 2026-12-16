"""Speed-up benchmark (Phase 5): same search, faster evaluation, identical results.

Three versions of the tuned evaluator run the same search to the same depth:
  reference   the straightforward Phase 4 code (piece_map plus per-square attacker loops)
  fast        bitboard version of the same maths (features.extract / tapered.terms)
  fast+cache  fast, plus the evaluation cache

Gates:
  1. all three give the same best move, score and node count in every position (a speed-up that
     changes a number is a bug);
  2. fast+cache is at least --min-speedup times faster than the reference in total.

Usage:
    python experiments/benchmarks/run_speed.py
    python experiments/benchmarks/run_speed.py --depth 5 --min-speedup 1.25

Exit code 1 if a gate fails. Timings depend on the machine; node counts do not.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from operator import mul
from pathlib import Path

import chess

from chess_ai.evaluation.base import Evaluator
from chess_ai.evaluation.cache import CachedEvaluator
from chess_ai.evaluation.tapered import MAX_PHASE, TunedEvaluator, terms_reference
from chess_ai.search.advanced import advanced_search
from chess_ai.search.table import TranspositionTable

HERE = Path(__file__).parent
NAMES = ["start", "kiwipete", "position3_endgame", "position5"]


class ReferenceEvaluator(TunedEvaluator):
    """The Phase 4 evaluation path, kept slow on purpose."""

    def evaluate(self, board: chess.Board) -> int:
        pst_mg, pst_eg, phase, feats = terms_reference(board)
        mg = pst_mg + sum(map(mul, self.mg, feats))
        eg = pst_eg + sum(map(mul, self.eg, feats))
        value = round((mg * phase + eg * (MAX_PHASE - phase)) / MAX_PHASE)
        return value if board.turn == chess.WHITE else -value


def search(fen: str, depth: int, evaluator: Evaluator):  # type: ignore[no-untyped-def]
    return advanced_search(
        chess.Board(fen),
        depth,
        evaluator,
        use_heuristics=True,
        quiescence=True,
        pvs=True,
        null_move=True,
        lmr=True,
        tt=TranspositionTable(16),
    )


def micro(evaluator: Evaluator, fens: list[str], repeat: int = 300) -> float:
    boards = [chess.Board(f) for f in fens]
    start = time.perf_counter()
    for _ in range(repeat):
        for b in boards:
            evaluator.evaluate(b)
    return (time.perf_counter() - start) / (repeat * len(boards)) * 1e6


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--min-speedup", type=float, default=1.25)
    args = parser.parse_args()

    data = json.loads((HERE / "positions.json").read_text(encoding="utf-8-sig"))["positions"]
    fens = [(p["name"], p["fen"]) for p in data if p["name"] in NAMES]
    print(f"Evaluation cost per call (average over {len(fens)} positions):")
    us_ref = micro(ReferenceEvaluator(), [f for _, f in fens])
    us_fast = micro(TunedEvaluator(), [f for _, f in fens])
    print(f"  reference {us_ref:6.1f} us   fast {us_fast:6.1f} us   ({us_ref / us_fast:.2f}x)\n")

    print(f"Same search to depth {args.depth}, time in seconds:")
    header = f"{'position':<20}{'nodes':>9}{'reference':>11}{'fast':>9}{'fast+cache':>12}{'hit':>6}"
    print(header)
    print("-" * len(header))
    totals = [0.0, 0.0, 0.0]
    ok = True
    for name, fen in fens:
        cache = CachedEvaluator(TunedEvaluator())
        runs = [
            search(fen, args.depth, ReferenceEvaluator()),
            search(fen, args.depth, TunedEvaluator()),
            search(fen, args.depth, cache),
        ]
        same = len({(r.best_move, r.score, r.nodes) for r in runs}) == 1
        ok &= same
        for i, r in enumerate(runs):
            totals[i] += r.time
        flag = "" if same else "  MISMATCH"
        print(
            f"{name:<20}{runs[0].nodes:>9,}{runs[0].time:>11.2f}{runs[1].time:>9.2f}"
            f"{runs[2].time:>12.2f}{cache.hit_rate:>6.0%}{flag}"
        )
    print("-" * len(header))
    print(f"{'TOTAL':<20}{'':>9}{totals[0]:>11.2f}{totals[1]:>9.2f}{totals[2]:>12.2f}")
    speedup = totals[0] / totals[2]
    print(f"\nspeed-up, fast+cache vs reference: {speedup:.2f}x")
    print(f"gate 1: identical best move, score and nodes everywhere: {'yes' if ok else 'NO'}")
    good = speedup >= args.min_speedup
    print(f"gate 2: speed-up >= {args.min_speedup}x: {'yes' if good else 'NO'}")
    ok &= good
    print("\nPASS" if ok else "\nFAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
