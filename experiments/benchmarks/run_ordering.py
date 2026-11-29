"""Move-ordering benchmark: nodes, first-move cutoff rate and speed, unordered vs ordered.

Usage:
    python experiments/benchmarks/run_ordering.py
    python experiments/benchmarks/run_ordering.py --depth 4 --names start
    python experiments/benchmarks/run_ordering.py --min-reduction 1.5 --min-first-cutoff 0.6

Exit code 1 if the score differs or a gate fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import chess

from chess_ai.evaluation.material import MaterialEvaluator
from chess_ai.search.negamax import negamax

HERE = Path(__file__).parent
DEFAULT_NAMES = ["start", "kiwipete", "position3_endgame", "position5"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--names", nargs="*", default=DEFAULT_NAMES)
    parser.add_argument("--min-reduction", type=float, default=0.0)
    parser.add_argument("--min-first-cutoff", type=float, default=0.0)
    args = parser.parse_args()

    data = json.loads((HERE / "positions.json").read_text(encoding="utf-8-sig"))["positions"]
    positions = [p for p in data if p["name"] in args.names]
    evaluator = MaterialEvaluator()

    print(
        f"{'position':<20}{'plain nodes':>13}{'ordered nodes':>15}{'reduction':>11}"
        f"{'1st-move cut':>14}{'same score':>12}"
    )
    print("-" * 85)
    tot_plain = tot_ord = tot_cut = tot_first = 0
    ok = True
    for p in positions:
        plain = negamax(chess.Board(p["fen"]), args.depth, evaluator)
        ordered = negamax(chess.Board(p["fen"]), args.depth, evaluator, order=True)
        same = plain.score == ordered.score
        ok &= same
        tot_plain += plain.nodes
        tot_ord += ordered.nodes
        tot_cut += ordered.cutoffs
        tot_first += ordered.first_move_cutoffs
        print(
            f"{p['name']:<20}{plain.nodes:>13,}{ordered.nodes:>15,}"
            f"{plain.nodes / ordered.nodes:>10.2f}x"
            f"{ordered.first_move_cutoff_rate:>13.0%}{'yes' if same else 'NO':>12}"
        )
    reduction = tot_plain / tot_ord
    first_rate = tot_first / tot_cut if tot_cut else 0.0
    print("-" * 85)
    print(f"{'TOTAL':<20}{tot_plain:>13,}{tot_ord:>15,}{reduction:>10.2f}x{first_rate:>13.0%}")

    if reduction < args.min_reduction:
        print(f"FAIL: reduction {reduction:.2f}x < {args.min_reduction}x")
        ok = False
    if first_rate < args.min_first_cutoff:
        print(f"FAIL: first-move cutoff {first_rate:.0%} < {args.min_first_cutoff:.0%}")
        ok = False
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
