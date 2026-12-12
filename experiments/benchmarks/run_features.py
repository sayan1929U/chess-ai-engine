"""Transposition table and quiescence benchmark (Phase 2, Steps 5 and 6).

Part 1, transposition table: iterative deepening with killers/history, with and without a TT.
        The score must not change; nodes should drop; the hit rate shows how much was reused.
Part 2, quiescence: the horizon-effect position and the tactics puzzles must be solved with
        quiescence on, and the table shows what it costs in nodes (it is slower, not faster:
        it buys correctness at the leaves).

Usage:
    python experiments/benchmarks/run_features.py
    python experiments/benchmarks/run_features.py --depth 5 --min-tt-reduction 1.5

Exit code 1 if a score changes, a puzzle fails, or the TT gate is missed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import chess

from chess_ai.evaluation.material import MaterialEvaluator
from chess_ai.search.advanced import advanced_search
from chess_ai.search.table import TranspositionTable
from chess_ai.types import MATE

HERE = Path(__file__).parent
NAMES = ["start", "kiwipete", "position3_endgame", "position5"]
HORIZON = "3qk3/8/8/3p4/8/8/8/3QK3 w - - 0 1"


def load(path: Path) -> list[dict]:  # type: ignore[type-arg]
    return json.loads(path.read_text(encoding="utf-8-sig"))["puzzles"]  # type: ignore[no-any-return]


def part_tt(depth: int, min_reduction: float) -> bool:
    data = json.loads((HERE / "positions.json").read_text(encoding="utf-8-sig"))["positions"]
    fens = [(p["name"], p["fen"]) for p in data if p["name"] in NAMES]
    ev = MaterialEvaluator()
    print(f"Part 1: transposition table, iterative deepening to depth {depth}")
    print("  columns: nodes with neither | TT only | killers/history only | both")
    header = (
        f"{'position':<20}{'neither':>10}{'TT':>10}{'K/H':>10}{'both':>10}{'TT gain':>9}{'same':>6}"
    )
    print(header)
    print("-" * len(header))
    totals = [0, 0, 0, 0]
    ok = True
    for name, fen in fens:
        counts = []
        scores = set()
        for heuristics in (False, True):
            for use_tt in (False, True):
                tt = TranspositionTable(64) if use_tt else None
                r = advanced_search(chess.Board(fen), depth, ev, use_heuristics=heuristics, tt=tt)
                counts.append(r.nodes)
                scores.add(r.score)
        neither, tt_only, kh_only, both = counts[0], counts[1], counts[2], counts[3]
        same = len(scores) == 1
        ok &= same
        for i, c in enumerate((neither, tt_only, kh_only, both)):
            totals[i] += c
        flag = "yes" if same else "NO"
        print(
            f"{name:<20}{neither:>10,}{tt_only:>10,}{kh_only:>10,}{both:>10,}"
            f"{neither / tt_only:>8.2f}x{flag:>6}"
        )
    print("-" * len(header))
    gain = totals[0] / totals[1]
    print(
        f"{'TOTAL':<20}{totals[0]:>10,}{totals[1]:>10,}{totals[2]:>10,}{totals[3]:>10,}"
        f"{gain:>8.2f}x"
    )
    print("  note: TT and killers/history both improve move ordering, so their gains overlap.")
    if gain < min_reduction:
        print(f"FAIL: TT reduction {gain:.2f}x < {min_reduction}x")
        ok = False
    return ok


def solved(puzzle: dict, quiescence: bool) -> bool:  # type: ignore[type-arg]
    board = chess.Board(puzzle["fen"])
    result = advanced_search(
        board,
        puzzle["depth"],
        MaterialEvaluator(),
        use_heuristics=True,
        tt=TranspositionTable(16),
        quiescence=quiescence,
    )
    if "mate_in_plies" in puzzle:
        return result.score == MATE - puzzle["mate_in_plies"]
    return result.best_move is not None and result.best_move.uci() in puzzle["moves"]


def part_quiescence() -> bool:
    ev = MaterialEvaluator()
    print("\nPart 2: quiescence search")
    plain = advanced_search(chess.Board(HORIZON), 1, ev, iterative=False)
    quiet = advanced_search(chess.Board(HORIZON), 1, ev, iterative=False, quiescence=True)
    plain_bad = plain.best_move == chess.Move.from_uci("d1d5")
    quiet_ok = quiet.best_move != chess.Move.from_uci("d1d5")
    print(
        f"  horizon position, depth 1: plain falls for Qxd5 = {plain_bad}, "
        f"quiescence avoids it = {quiet_ok}"
    )
    puzzles = load(HERE.parents[1] / "tests/fixtures/phase1_tactics.json")
    results = [(p["name"], solved(p, True)) for p in puzzles]
    count = sum(ok for _, ok in results)
    print(f"  tactics puzzles solved with quiescence: {count}/{len(results)}")
    for name, ok in results:
        if not ok:
            print(f"    FAILED: {name}")

    data = json.loads((HERE / "positions.json").read_text(encoding="utf-8-sig"))["positions"]
    print(f"\n  {'position':<20}{'depth 3 plain':>15}{'with quiescence':>17}{'cost':>8}")
    for p in data:
        if p["name"] not in NAMES:
            continue
        a = advanced_search(chess.Board(p["fen"]), 3, ev, use_heuristics=True)
        b = advanced_search(chess.Board(p["fen"]), 3, ev, use_heuristics=True, quiescence=True)
        print(f"  {p['name']:<20}{a.nodes:>15,}{b.nodes:>17,}{b.nodes / a.nodes:>7.1f}x")
    return plain_bad and quiet_ok and count == len(results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--min-tt-reduction", type=float, default=1.0)
    args = parser.parse_args()
    ok = part_tt(args.depth, args.min_tt_reduction)
    ok &= part_quiescence()
    print("\nPASS" if ok else "\nFAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
