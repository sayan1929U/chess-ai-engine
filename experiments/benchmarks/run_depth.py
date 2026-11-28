"""Fixed-depth benchmark: nodes, speed and agreement between searchers.

Works before AND after each step: a searcher that is not written yet is skipped, so the
same command gives you the "before" baseline and the "after" comparison.

Usage:
    python experiments/benchmarks/run_depth.py --searchers minimax            # Step 3 baseline
    python experiments/benchmarks/run_depth.py                                # Step 4 comparison
    python experiments/benchmarks/run_depth.py --depth 4 --names start
    python experiments/benchmarks/run_depth.py --min-reduction 5              # pass/fail gate

Writes experiments/results/depth_<searchers>.csv.
Exit code 1 means a searcher disagreed with the first one, or a gate failed.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import sys
from collections.abc import Callable
from pathlib import Path

import chess

from chess_ai.evaluation.material import MaterialEvaluator
from chess_ai.types import SearchResult

HERE = Path(__file__).parent
RESULTS = HERE.parent / "results"

SEARCHERS = {
    "minimax": ("chess_ai.search.minimax", "minimax"),
    "negamax": ("chess_ai.search.negamax", "negamax"),
}
DEFAULT_NAMES = ["start", "kiwipete", "position3_endgame", "position5"]

Searcher = Callable[[chess.Board, int, MaterialEvaluator], SearchResult]


def load(name: str) -> Searcher:
    module, function = SEARCHERS[name]
    return getattr(importlib.import_module(module), function)  # type: ignore[no-any-return]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--depth", type=int, default=3, help="runs depths 1..depth")
    parser.add_argument("--searchers", nargs="+", default=["minimax", "negamax"], choices=SEARCHERS)
    parser.add_argument("--names", nargs="*", default=DEFAULT_NAMES, help="position names")
    parser.add_argument("--positions", type=Path, default=HERE / "positions.json")
    parser.add_argument("--min-reduction", type=float, default=0.0, help="gate at deepest depth")
    args = parser.parse_args()

    positions = [
        p for p in json.loads(args.positions.read_text())["positions"] if p["name"] in args.names
    ]
    evaluator = MaterialEvaluator()

    # Keep only the searchers that are already implemented.
    ready: dict[str, Searcher] = {}
    for name in args.searchers:
        fn = load(name)
        try:
            fn(chess.Board(), 1, evaluator)
            ready[name] = fn
        except NotImplementedError:
            print(f"[skip] {name} is not implemented yet")
    if not ready:
        sys.exit("nothing to run")
    names = list(ready)
    compare = len(names) >= 2

    header = f"{'position':<20}{'d':>2}"
    for n in names:
        header += f"{n + ' nodes':>17}{n + ' nps':>14}"
    if compare:
        header += f"{'reduction':>11}{'same':>7}"
    print("\n" + header)
    print("-" * len(header))

    rows: list[dict[str, object]] = []
    failed = False
    gate_results: list[tuple[str, float]] = []

    for pos in positions:
        for depth in range(1, args.depth + 1):
            results = {n: ready[n](chess.Board(pos["fen"]), depth, evaluator) for n in names}
            row: dict[str, object] = {"position": pos["name"], "depth": depth}
            line = f"{pos['name']:<20}{depth:>2}"
            for n, r in results.items():
                line += f"{r.nodes:>17,}{r.nps:>14,.0f}"
                row[f"{n}_nodes"] = r.nodes
                row[f"{n}_time"] = round(r.time, 4)
                row[f"{n}_nps"] = round(r.nps)
            if compare:
                first, second = results[names[0]], results[names[1]]
                same = first.score == second.score and first.best_move == second.best_move
                reduction = first.nodes / second.nodes
                line += f"{reduction:>10.1f}x{str(same):>7}"
                row["reduction"] = round(reduction, 2)
                row["same_result"] = same
                failed |= not same
                if depth == args.depth:
                    gate_results.append((pos["name"], reduction))
            print(line)
            rows.append(row)

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"depth_{'_'.join(names)}.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {out}")

    if compare and args.min_reduction > 0:
        print(f"\nGate: reduction at depth {args.depth} must be >= {args.min_reduction}x")
        for name, reduction in gate_results:
            ok = reduction >= args.min_reduction
            failed |= not ok
            print(f"  {'PASS' if ok else 'FAIL'}  {name:<20}{reduction:>6.1f}x")
    if compare:
        print("\nAll searchers agree." if not failed else "\nFAILED: see rows above.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
