"""Pruning ablation (Phase 3): PVS, null-move pruning and late move reductions.

Every row uses the Phase 2 search (PST evaluation, ordering, killers/history, transposition
table, quiescence) and adds the features one at a time, then all together.

Gates:
  1. PVS is exact: with material evaluation and an exact TT its score equals plain alpha-beta.
  2. All three together use at least --min-reduction times fewer nodes in total (1.89x at depth 5;
     it grows with depth: about 2.6x at depth 6).
  3. The best move agrees with the Phase 2 search in at least --min-agree of the positions.
  4. Every tactics puzzle is solved with all features on (one extra ply, because LMR is not
     exact at a fixed depth).

Usage:
    python experiments/benchmarks/run_pruning.py
    python experiments/benchmarks/run_pruning.py --depth 5 --min-reduction 1.5

Exit code 1 if a gate fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import chess

from chess_ai.evaluation.material import MaterialEvaluator
from chess_ai.evaluation.pst import PSTEvaluator
from chess_ai.search.advanced import advanced_search
from chess_ai.search.negamax import negamax
from chess_ai.search.table import TranspositionTable
from chess_ai.types import MATE

HERE = Path(__file__).parent
NAMES = ["start", "kiwipete", "position3_endgame", "position5"]
ROWS = {
    "Phase 2": {},
    "+PVS": {"pvs": True},
    "+null": {"null_move": True},
    "+LMR": {"lmr": True},
    "ALL": {"pvs": True, "null_move": True, "lmr": True},
}


def run(fen: str, depth: int, **flags: bool):  # type: ignore[no-untyped-def]
    return advanced_search(
        chess.Board(fen),
        depth,
        PSTEvaluator(),
        use_heuristics=True,
        quiescence=True,
        tt=TranspositionTable(32),
        **flags,
    )


def gate_pvs_exact(fens: list[str]) -> bool:
    ev = MaterialEvaluator()
    ok = True
    for fen in fens:
        plain = negamax(chess.Board(fen), 4, ev).score
        pvs = advanced_search(
            chess.Board(fen),
            4,
            ev,
            iterative=False,
            pvs=True,
            tt=TranspositionTable(16),
            exact_tt=True,
        ).score
        ok &= plain == pvs
    print(f"gate 1: PVS score equals plain alpha-beta (depth 4, {len(fens)} positions): ", end="")
    print("yes" if ok else "NO")
    return ok


def gate_puzzles() -> bool:
    path = HERE.parents[1] / "tests/fixtures/phase1_tactics.json"
    puzzles = json.loads(path.read_text(encoding="utf-8-sig"))["puzzles"]
    solved = 0
    for p in puzzles:
        r = advanced_search(
            chess.Board(p["fen"]),
            p["depth"] + 1,
            MaterialEvaluator(),
            use_heuristics=True,
            quiescence=True,
            pvs=True,
            null_move=True,
            lmr=True,
            tt=TranspositionTable(16),
        )
        if "mate_in_plies" in p:
            solved += r.score == MATE - p["mate_in_plies"]
        else:
            solved += r.best_move is not None and r.best_move.uci() in p["moves"]
    print(f"gate 4: tactics puzzles solved with all features: {solved}/{len(puzzles)}")
    return solved == len(puzzles)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--min-reduction", type=float, default=1.5)
    parser.add_argument("--min-agree", type=float, default=0.75)
    args = parser.parse_args()

    data = json.loads((HERE / "positions.json").read_text(encoding="utf-8-sig"))["positions"]
    pos = [(p["name"], p["fen"]) for p in data if p["name"] in NAMES]
    print(f"Pruning ablation, PST evaluation, depth {args.depth} (nodes; lower is better)\n")
    cols = list(ROWS)
    print(f"{'position':<20}" + "".join(f"{c:>10}" for c in cols) + f"{'gain':>8}{'move':>7}")
    totals = dict.fromkeys(cols, 0)
    agree = 0
    for name, fen in pos:
        results = {c: run(fen, args.depth, **ROWS[c]) for c in cols}
        for c in cols:
            totals[c] += results[c].nodes
        same = results["ALL"].best_move == results["Phase 2"].best_move
        agree += same
        gain = results["Phase 2"].nodes / results["ALL"].nodes
        print(
            f"{name:<20}"
            + "".join(f"{results[c].nodes:>10,}" for c in cols)
            + f"{gain:>7.2f}x{'same' if same else 'diff':>7}"
        )
    total_gain = totals["Phase 2"] / totals["ALL"]
    print(f"{'TOTAL':<20}" + "".join(f"{totals[c]:>10,}" for c in cols) + f"{total_gain:>7.2f}x")
    print("note: the features overlap (PVS alone helps ordering, null-move and LMR prune).\n")

    ok = gate_pvs_exact([f for _, f in pos])
    good = total_gain >= args.min_reduction
    print(f"gate 2: all features >= {args.min_reduction}x fewer nodes: {total_gain:.2f}x")
    ok &= good
    rate = agree / len(pos)
    good = rate >= args.min_agree
    print(f"gate 3: best move agrees with Phase 2: {agree}/{len(pos)}")
    ok &= good
    ok &= gate_puzzles()
    print("\nPASS" if ok else "\nFAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
