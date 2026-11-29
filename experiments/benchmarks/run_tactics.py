"""Tactical solve-rate benchmark (Step 7): how many puzzles does the engine solve?

Usage:
    python experiments/benchmarks/run_tactics.py
    python experiments/benchmarks/run_tactics.py --search minimax --max-depth 3
    python experiments/benchmarks/run_tactics.py --min-solve 1.0        # pass/fail gate

Reads tests/fixtures/phase1_tactics.json, the same puzzles the tests use.
A mate puzzle is solved when the score equals MATE - plies (the engine found a FORCED mate
of exactly that length); a material puzzle is solved when the best move is in the answer set.
Exit code 1 if the solve rate is below --min-solve.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import chess

from chess_ai.engine import Engine
from chess_ai.types import MATE, SearchConfig

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "phase1_tactics.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--search", default="negamax", choices=["minimax", "negamax"])
    parser.add_argument("--max-depth", type=int, default=99, help="skip puzzles needing more depth")
    parser.add_argument("--min-solve", type=float, default=0.0, help="gate, e.g. 1.0")
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    args = parser.parse_args()

    puzzles = json.loads(args.fixture.read_text(encoding="utf-8-sig"))["puzzles"]
    puzzles = [p for p in puzzles if p["depth"] <= args.max_depth]

    header = (
        f"{'puzzle':<26}{'depth':>5}{'expected':>12}{'found':>14}{'nodes':>10}{'ms':>8}{'ok':>6}"
    )
    print(f"{args.search}\n")
    print(header)
    print("-" * len(header))

    solved, total_nodes, total_time = 0, 0, 0.0
    for p in puzzles:
        board = chess.Board(p["fen"])
        result = Engine(SearchConfig(max_depth=p["depth"], search=args.search)).search(board)
        move = result.best_move.uci() if result.best_move else "-"
        if "mate_in_plies" in p:
            expected = f"mate in {(p['mate_in_plies'] + 1) // 2}"
            found_mate = result.score > MATE - 1000
            found = (
                f"mate in {(MATE - result.score + 1) // 2}"
                if found_mate
                else f"{result.score:+d} cp"
            )
            ok = result.score == MATE - p["mate_in_plies"]
        else:
            expected = "/".join(p["moves"])
            found = move
            ok = move in p["moves"]
        solved += ok
        total_nodes += result.nodes
        total_time += result.time
        print(
            f"{p['name']:<26}{p['depth']:>5}{expected:>12}{found:>14}"
            f"{result.nodes:>10,}{result.time * 1000:>8.0f}{'PASS' if ok else 'FAIL':>6}"
        )

    rate = solved / len(puzzles)
    print(f"\nsolved {solved}/{len(puzzles)} ({rate:.0%})   nodes: {total_nodes:,}", end="")
    print(f"   time: {total_time:.2f}s")
    if args.min_solve > 0:
        ok = rate >= args.min_solve
        print(f"Gate: solve rate >= {args.min_solve:.0%}  ->  {'PASS' if ok else 'FAIL'}")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
