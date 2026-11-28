"""Engine facade benchmark (Step 5): same answers as the raw searcher, tiny overhead.

Usage:
    python experiments/benchmarks/bench_engine.py
    python experiments/benchmarks/bench_engine.py --depth 3 --max-overhead 0.10

The facade copies the board and looks up the searcher, so it must (1) visit exactly the
same nodes and return the same move as calling the searcher directly, and (2) cost almost
nothing extra. Exit code 1 if either fails. Negative overhead is just timer noise.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

import chess

from chess_ai.engine import SEARCHERS, Engine
from chess_ai.evaluation.material import MaterialEvaluator
from chess_ai.types import SearchConfig

HERE = Path(__file__).parent


def best_wall_time(fn: Callable[[], object], repeats: int) -> float:
    """Fastest wall-clock time of `fn()` over several runs (reduces timer noise)."""
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best


def time_direct(name: str, fen: str, depth: int, repeats: int) -> float:
    searcher = SEARCHERS[name]
    evaluator = MaterialEvaluator()
    return best_wall_time(lambda: searcher(chess.Board(fen), depth, evaluator), repeats)


def time_engine(name: str, fen: str, depth: int, repeats: int) -> float:
    engine = Engine(SearchConfig(max_depth=depth, search=name))
    return best_wall_time(lambda: engine.search(chess.Board(fen)), repeats)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--max-overhead", type=float, default=0.20, help="allowed, 0.20 = 20%%")
    parser.add_argument("--names", nargs="*", default=["start", "position3_endgame", "position5"])
    parser.add_argument("--positions", type=Path, default=HERE / "positions.json")
    args = parser.parse_args()

    positions = [
        p for p in json.loads(args.positions.read_text())["positions"] if p["name"] in args.names
    ]
    evaluator = MaterialEvaluator()

    header = f"{'position':<20}{'searcher':<9}{'nodes direct':>13}{'nodes engine':>13}"
    header += f"{'direct ms':>11}{'engine ms':>11}{'overhead':>10}{'ok':>6}"
    print(header)
    print("-" * len(header))

    failed = False
    for pos in positions:
        fen = pos["fen"]
        for name, searcher in SEARCHERS.items():
            direct = searcher(chess.Board(fen), args.depth, evaluator)
            engine = Engine(SearchConfig(max_depth=args.depth, search=name))
            via = engine.search(chess.Board(fen))
            t_direct = time_direct(name, fen, args.depth, args.repeats)
            t_engine = time_engine(name, fen, args.depth, args.repeats)
            overhead = (t_engine - t_direct) / t_direct
            same = (direct.nodes, direct.score, direct.best_move) == (
                via.nodes,
                via.score,
                via.best_move,
            )
            ok = same and overhead <= args.max_overhead
            failed |= not ok
            print(
                f"{pos['name']:<20}{name:<9}{direct.nodes:>13,}{via.nodes:>13,}"
                f"{t_direct * 1000:>11.1f}{t_engine * 1000:>11.1f}{overhead:>9.1%}"
                f"{'PASS' if ok else 'FAIL':>6}"
            )

    if failed:
        print("\nFAILED")
    else:
        print(f"\nPASS: identical results, overhead <= {args.max_overhead:.0%}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
