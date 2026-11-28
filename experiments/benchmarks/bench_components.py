"""Micro-benchmarks for the Phase 1 building blocks (Steps 1-3).

Usage:
    python experiments/benchmarks/bench_components.py
    python experiments/benchmarks/bench_components.py --seconds 2

Each line is "how many times per second can this run?". Speeds depend on your machine,
so compare runs on the SAME machine only. The point is to see where the time goes:
if list(legal_moves) and push/pop dominate, no search trick can fix that (Phase 5).
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

import chess

from chess_ai.evaluation.material import MaterialEvaluator
from chess_ai.search.terminal import has_legal_move, is_draw

HERE = Path(__file__).parent


def rate(fn: Callable[[chess.Board], object], boards: list[chess.Board], seconds: float) -> float:
    """Calls per second of fn over the boards, measured for about `seconds`."""
    calls = 0
    start = time.perf_counter()
    while time.perf_counter() - start < seconds:
        for board in boards:
            fn(board)
        calls += len(boards)
    return calls / (time.perf_counter() - start)


def push_pop(board: chess.Board) -> None:
    move = next(iter(board.legal_moves))
    board.push(move)
    board.pop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seconds", type=float, default=1.0, help="time per component")
    parser.add_argument("--positions", type=Path, default=HERE / "positions.json")
    args = parser.parse_args()

    fens = [p["fen"] for p in json.loads(args.positions.read_text())["positions"]]
    boards = [chess.Board(f) for f in fens]
    ev = MaterialEvaluator()

    rows = [
        ("Step 1  material.evaluate", lambda b: ev.evaluate(b)),
        ("Step 2  has_legal_move", has_legal_move),
        ("Step 2  is_draw", is_draw),
        ("ref     list(legal_moves)", lambda b: list(b.legal_moves)),
        ("ref     push + pop", push_pop),
    ]

    print(f"{len(boards)} positions, {args.seconds}s per component\n")
    print(f"{'component':<28}{'calls/sec':>14}")
    print("-" * 42)
    for name, fn in rows:
        print(f"{name:<28}{rate(fn, boards, args.seconds):>14,.0f}")


if __name__ == "__main__":
    main()
