"""Piece-square tables vs plain material: a short match with the same search settings.

Both engines use the same search (ordering, iterative deepening, killers/history, transposition
table, quiescence); only the evaluation differs. Games start from a few random opening moves
(seeded, so the run is repeatable) and the colours alternate. Games are cut off after --max-plies
and adjudicated by material: a lead of 300 centipawns wins, otherwise it is a draw.

Usage:
    python experiments/benchmarks/run_pst.py
    python experiments/benchmarks/run_pst.py --games 12 --depth 3 --min-score 0.5

Exit code 1 if the PST engine scores below --min-score.
"""

from __future__ import annotations

import argparse
import random
import sys
import time

import chess

from chess_ai.engine import Engine
from chess_ai.evaluation.material import MaterialEvaluator
from chess_ai.types import SearchConfig

ADJUDICATE = 300


def make_engine(evaluator: str, depth: int) -> Engine:
    return Engine(
        SearchConfig(
            max_depth=depth,
            evaluator=evaluator,
            use_ordering=True,
            use_heuristics=True,
            use_iterative_deepening=True,
            use_tt=True,
            use_quiescence=True,
            tt_size_mb=16,
        )
    )


def play(white: Engine, black: Engine, opening_seed: int, max_plies: int) -> tuple[float, int]:
    """Result for White (1, 0.5, 0) and the number of plies played."""
    rng = random.Random(opening_seed)
    board = chess.Board()
    for _ in range(4):
        board.push(rng.choice(list(board.legal_moves)))
    white.new_game()
    black.new_game()
    plies = 0
    while not board.is_game_over(claim_draw=True) and plies < max_plies:
        engine = white if board.turn == chess.WHITE else black
        move = engine.search(board).best_move
        assert move is not None
        board.push(move)
        plies += 1
    if board.is_checkmate():
        return (0.0 if board.turn == chess.WHITE else 1.0), plies
    if board.is_game_over(claim_draw=True):
        return 0.5, plies
    lead = MaterialEvaluator().evaluate(board.copy())
    lead = lead if board.turn == chess.WHITE else -lead  # from White's point of view
    return (1.0 if lead >= ADJUDICATE else 0.0 if lead <= -ADJUDICATE else 0.5), plies


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--max-plies", type=int, default=80)
    parser.add_argument("--min-score", type=float, default=0.0)
    args = parser.parse_args()

    pst = make_engine("pst", args.depth)
    material = make_engine("material", args.depth)
    points = 0.0
    wins = draws = losses = 0
    print(f"PST vs material, depth {args.depth}, {args.games} games, up to {args.max_plies} plies")
    print(f"{'game':>4}{'PST plays':>11}{'result':>9}{'plies':>7}{'seconds':>9}")
    for game in range(args.games):
        pst_white = game % 2 == 0
        start = time.perf_counter()
        white, black = (pst, material) if pst_white else (material, pst)
        result, plies = play(white, black, game // 2, args.max_plies)
        pst_points = result if pst_white else 1.0 - result
        points += pst_points
        wins += pst_points == 1.0
        draws += pst_points == 0.5
        losses += pst_points == 0.0
        text = {1.0: "win", 0.5: "draw", 0.0: "loss"}[pst_points]
        colour = "White" if pst_white else "Black"
        print(f"{game + 1:>4}{colour:>11}{text:>9}{plies:>7}{time.perf_counter() - start:>9.1f}")
    score = points / args.games
    print(f"\nPST: +{wins} ={draws} -{losses}  score {score:.0%}")
    if score < args.min_score:
        print(f"FAIL: score {score:.0%} < {args.min_score:.0%}")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
