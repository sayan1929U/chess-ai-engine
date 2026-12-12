"""Iterative deepening benchmark: cost vs fixed depth, and behaviour under a time limit.

Part 1 (deterministic): fixed-depth plain, fixed-depth ordered, iterative deepening + ordering.
        Scores must be identical; node counts show what the repeated shallow searches cost.
Part 2 (machine-dependent): depth reached inside a time budget, and whether the limit held.

Usage:
    python experiments/benchmarks/run_iterative.py
    python experiments/benchmarks/run_iterative.py --depth 4 --budget 1.0

Exit code 1 if scores differ or the time limit is overshot.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import chess

from chess_ai.evaluation.material import MaterialEvaluator
from chess_ai.search.iterative import iterative_deepening
from chess_ai.search.negamax import negamax

HERE = Path(__file__).parent
DEFAULT_NAMES = ["start", "kiwipete", "position3_endgame", "position5"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--budget", type=float, default=0.5, help="seconds per move, part 2")
    parser.add_argument("--names", nargs="*", default=DEFAULT_NAMES)
    parser.add_argument("--max-overshoot", type=float, default=0.25, help="allowed extra seconds")
    args = parser.parse_args()

    data = json.loads((HERE / "positions.json").read_text(encoding="utf-8-sig"))["positions"]
    positions = [p for p in data if p["name"] in args.names]
    ev = MaterialEvaluator()
    ok = True

    print(f"Part 1: fixed depth {args.depth} vs iterative deepening (nodes are totals)")
    print(f"{'position':<20}{'plain':>11}{'ordered':>11}{'iter+order':>12}{'same score':>12}")
    print("-" * 66)
    for p in positions:
        plain = negamax(chess.Board(p["fen"]), args.depth, ev)
        ordered = negamax(chess.Board(p["fen"]), args.depth, ev, order=True)
        deepened = iterative_deepening(chess.Board(p["fen"]), args.depth, ev)
        same = plain.score == ordered.score == deepened.score
        ok &= same
        print(
            f"{p['name']:<20}{plain.nodes:>11,}{ordered.nodes:>11,}{deepened.nodes:>12,}"
            f"{'yes' if same else 'NO':>12}"
        )

    print(f"\nPart 2: {args.budget}s per move, depth limit 30")
    print(f"{'position':<20}{'depth':>7}{'nodes':>11}{'seconds':>10}{'limit held':>12}")
    print("-" * 60)
    for p in positions:
        board = chess.Board(p["fen"])
        start = time.perf_counter()
        r = iterative_deepening(board, 30, ev, time_limit=args.budget)
        elapsed = time.perf_counter() - start
        held = elapsed <= args.budget + args.max_overshoot and board.fen() == p["fen"]
        ok &= held and r.best_move in board.legal_moves
        flag = "yes" if held else "NO"
        print(f"{p['name']:<20}{r.depth:>7}{r.nodes:>11,}{elapsed:>10.2f}{flag:>12}")

    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
