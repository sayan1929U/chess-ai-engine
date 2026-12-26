"""Self-play demo (Phase 7): the engine plays itself and the games are saved as PGN.

This is the first step of an AlphaZero-style loop (play, record, learn from the results), kept
small: no learning happens here. The PGN opens in any chess GUI or in lichess's analysis board,
and the same games could feed the training scripts in experiments/tuning and experiments/training.

Usage:
    python experiments/selfplay.py --games 6 --movetime 0.2
    python experiments/selfplay.py --games 20 --depth 3 --out experiments/results/selfplay.pgn

Games start after a few seeded random moves (so they differ), stop at --max-plies, and unfinished
games are labelled "*" in the PGN rather than guessed.
"""

from __future__ import annotations

import argparse
import dataclasses
import random
import time
from datetime import date
from pathlib import Path

import chess
import chess.pgn

from chess_ai.engine import Engine
from chess_ai.interfaces.uci import default_config

ROOT = Path(__file__).resolve().parents[1]


def play_game(
    engine: Engine,
    seed: int,
    movetime: float,
    depth: int | None,
    max_plies: int,
    random_plies: int = 4,
) -> chess.pgn.Game:
    rng = random.Random(seed)
    board = chess.Board()
    engine.new_game()
    moves: list[chess.Move] = []
    while not board.is_game_over(claim_draw=True) and len(moves) < max_plies:
        if len(moves) < random_plies:
            move = rng.choice(list(board.legal_moves))
        elif depth is not None:
            move = engine.search(board, depth=depth).best_move  # type: ignore[assignment]
        else:
            move = engine.search(board, time_limit=movetime).best_move  # type: ignore[assignment]
        moves.append(move)
        board.push(move)
    game = chess.pgn.Game()
    game.headers["Event"] = "Self-play demo"
    game.headers["Site"] = "chess-ai-engine"
    game.headers["Date"] = date.today().strftime("%Y.%m.%d")
    game.headers["Round"] = str(seed + 1)
    game.headers["White"] = game.headers["Black"] = "ChessAI"
    game.headers["Result"] = (
        board.result(claim_draw=True) if board.is_game_over(claim_draw=True) else "*"
    )
    node: chess.pgn.GameNode = game
    for move in moves:
        node = node.add_variation(move)
    return game


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--games", type=int, default=6)
    parser.add_argument("--movetime", type=float, default=0.2)
    parser.add_argument("--depth", type=int, default=None, help="fixed depth instead of a clock")
    parser.add_argument("--max-plies", type=int, default=160)
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=ROOT / "experiments/results/selfplay.pgn")
    args = parser.parse_args()

    config = dataclasses.replace(default_config(hash_mb=16, use_book=False))
    engine = Engine(config)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tally: dict[str, int] = {}
    total_plies = 0
    start = time.perf_counter()
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for i in range(args.games):
            game = play_game(engine, args.start_seed + i, args.movetime, args.depth, args.max_plies)
            result = game.headers["Result"]
            plies = sum(1 for _ in game.mainline_moves())
            tally[result] = tally.get(result, 0) + 1
            total_plies += plies
            print(f"game {i + 1}/{args.games}: {result}  {plies} plies", flush=True)
            print(game, file=handle, end="\n\n")
    print(f"\nresults: {tally}  (1-0 White, 0-1 Black, 1/2-1/2 draw, * unfinished)")
    print(f"{total_plies} plies in {time.perf_counter() - start:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
