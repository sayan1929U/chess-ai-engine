"""Playing-strength benchmark (Step 6): the engine plays full games against a random mover.

Usage:
    python experiments/benchmarks/run_vs_random.py                       # depth 3, 10 games
    python experiments/benchmarks/run_vs_random.py --depth 2 --games 20
    python experiments/benchmarks/run_vs_random.py --min-score 0.95      # pass/fail gate

Colours alternate and every game is seeded, so results are reproducible.
Score = (wins + 0.5 * draws) / games. Exit code 1 if the score is below --min-score.
A game that reaches --max-plies is scored as a draw ("max plies").
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import chess

from chess_ai.engine import Engine
from chess_ai.types import SearchConfig

RESULTS = Path(__file__).parent.parent / "results"


@dataclass
class GameResult:
    result: str  # win | draw | loss
    reason: str
    plies: int
    engine_moves: int
    nodes: int
    engine_time: float


def play_game(config: SearchConfig, engine_is_white: bool, seed: int, max_plies: int) -> GameResult:
    rng = random.Random(seed)
    engine = Engine(config)
    engine_color = chess.WHITE if engine_is_white else chess.BLACK
    board = chess.Board()
    nodes, engine_moves, engine_time = 0, 0, 0.0

    while not board.is_game_over(claim_draw=True) and board.ply() < max_plies:
        if board.turn == engine_color:
            result = engine.search(board)
            move = result.best_move
            assert move is not None and move in board.legal_moves, "engine played an illegal move"
            nodes += result.nodes
            engine_time += result.time
            engine_moves += 1
            board.push(move)
        else:
            board.push(rng.choice(list(board.legal_moves)))

    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        verdict, reason = "draw", "max plies"
    elif outcome.winner is None:
        verdict, reason = "draw", outcome.termination.name.lower().replace("_", " ")
    else:
        verdict = "win" if outcome.winner == engine_color else "loss"
        reason = outcome.termination.name.lower().replace("_", " ")
    return GameResult(verdict, reason, board.ply(), engine_moves, nodes, engine_time)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--search", default="negamax", choices=["minimax", "negamax"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-plies", type=int, default=300)
    parser.add_argument("--min-score", type=float, default=0.0, help="gate, e.g. 0.95")
    args = parser.parse_args()

    config = SearchConfig(max_depth=args.depth, search=args.search)
    print(f"engine: {args.search} depth {args.depth}   vs   random mover   ({args.games} games)\n")
    print(f"{'game':>4}  {'engine':<8}{'result':<8}{'reason':<24}{'plies':>6}{'nodes/move':>12}")
    print("-" * 64)

    games: list[GameResult] = []
    for i in range(args.games):
        engine_is_white = i % 2 == 0
        g = play_game(config, engine_is_white, args.seed + i, args.max_plies)
        games.append(g)
        per_move = g.nodes / max(g.engine_moves, 1)
        side = "white" if engine_is_white else "black"
        print(f"{i + 1:>4}  {side:<8}{g.result:<8}{g.reason:<24}{g.plies:>6}{per_move:>12,.0f}")

    wins = sum(g.result == "win" for g in games)
    draws = sum(g.result == "draw" for g in games)
    losses = sum(g.result == "loss" for g in games)
    score = (wins + 0.5 * draws) / len(games)
    total_nodes = sum(g.nodes for g in games)
    total_time = sum(g.engine_time for g in games)
    total_moves = sum(g.engine_moves for g in games)
    print(f"\nW/D/L: {wins}/{draws}/{losses}   score: {score:.1%}")
    print(
        f"engine moves: {total_moves}   nodes/move: {total_nodes / total_moves:,.0f}   "
        f"avg time/move: {total_time / total_moves * 1000:.0f} ms   "
        f"nps: {total_nodes / total_time:,.0f}"
    )

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"vs_random_{args.search}_d{args.depth}.csv"
    with out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["game", "engine_white", "result", "reason", "plies", "nodes"])
        for i, g in enumerate(games):
            writer.writerow([i + 1, i % 2 == 0, g.result, g.reason, g.plies, g.nodes])
    print(f"Wrote {out}")

    if args.min_score > 0:
        ok = score >= args.min_score
        print(f"\nGate: score >= {args.min_score:.0%}  ->  {'PASS' if ok else 'FAIL'}")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
