"""Killer + history benchmark: iterative deepening with and without the heuristics.

Both columns use iterative deepening and MVV-LVA ordering; the only difference is killers and
history. Scores must be identical. Savings vary by position: they are a statistical gain,
not a guarantee for every position, so the gate is on the total.

Usage:
    python experiments/benchmarks/run_heuristics.py
    python experiments/benchmarks/run_heuristics.py --depth 5 --min-reduction 1.1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import chess

from chess_ai.evaluation.material import MaterialEvaluator
from chess_ai.search.iterative import iterative_deepening

HERE = Path(__file__).parent
DEFAULT_NAMES = ["start", "kiwipete", "position3_endgame", "position5"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--names", nargs="*", default=DEFAULT_NAMES)
    parser.add_argument("--min-reduction", type=float, default=1.0, help="gate on total nodes")
    args = parser.parse_args()

    data = json.loads((HERE / "positions.json").read_text(encoding="utf-8-sig"))["positions"]
    positions = [p for p in data if p["name"] in args.names]
    ev = MaterialEvaluator()

    print(
        f"{'position':<20}{'ID+order':>11}{'+killers/hist':>15}{'reduction':>11}{'same score':>12}"
    )
    print("-" * 69)
    base_total = smart_total = 0
    ok = True
    for p in positions:
        base = iterative_deepening(chess.Board(p["fen"]), args.depth, ev)
        smart = iterative_deepening(chess.Board(p["fen"]), args.depth, ev, use_heuristics=True)
        same = base.score == smart.score
        ok &= same
        base_total += base.nodes
        smart_total += smart.nodes
        ratio = base.nodes / smart.nodes
        flag = "yes" if same else "NO"
        print(f"{p['name']:<20}{base.nodes:>11,}{smart.nodes:>15,}{ratio:>10.2f}x{flag:>12}")
    total = base_total / smart_total
    print("-" * 69)
    print(f"{'TOTAL':<20}{base_total:>11,}{smart_total:>15,}{total:>10.2f}x")
    if total < args.min_reduction:
        print(f"FAIL: reduction {total:.2f}x < {args.min_reduction}x")
        ok = False
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
