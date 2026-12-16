"""Generate labelled positions for Texel tuning by engine self-play.

Each game starts with a few random moves, then the engine plays itself at a fixed depth (no
clock, so the data is the same on every machine). Now and then a random move is played to
widen the variety. From every game we keep quiet positions (not in check, last move not a
capture) every few plies, labelled with the game result from White's side: 1, 0.5 or 0.
Games that do not finish within --max-plies are thrown away rather than guessed at.

Usage:
    python experiments/tuning/generate.py --games 400 --out data/texel_positions.csv
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import chess

from chess_ai.engine import Engine
from chess_ai.types import SearchConfig

RESULTS = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}


def play_game(engine: Engine, seed: int, depth: int, max_plies: int, every: int):  # type: ignore[no-untyped-def]
    rng = random.Random(seed)
    board = chess.Board()
    for _ in range(6):
        if board.is_game_over():
            return None  # the random opening ended the game (a fast mate); skip it
        board.push(rng.choice(list(board.legal_moves)))
    if board.is_game_over():
        return None
    engine.new_game()
    kept: list[str] = []
    plies = 0
    while not board.is_game_over(claim_draw=True) and plies < max_plies:
        if rng.random() < 0.06 and plies < 60:
            move = rng.choice(list(board.legal_moves))
        else:
            move = engine.search(board, depth=depth).best_move
            assert move is not None
        was_capture = board.is_capture(move)
        board.push(move)
        plies += 1
        if plies % every == 0 and not was_capture and not board.is_check():
            kept.append(board.fen())
    if not board.is_game_over(claim_draw=True):
        return None
    return RESULTS[board.result(claim_draw=True)], kept


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--games", type=int, default=400)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--max-plies", type=int, default=200)
    parser.add_argument("--every", type=int, default=3)
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("data/texel_positions.csv"))
    args = parser.parse_args()

    engine = Engine(
        SearchConfig(
            max_depth=args.depth,
            evaluator="pst",
            use_ordering=True,
            use_heuristics=True,
            use_tt=True,
            use_quiescence=True,
            use_pvs=True,
            use_null_move=True,
            use_iterative_deepening=True,
            tt_size_mb=8,
        )
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    games = rows = 0
    counts = {1.0: 0, 0.5: 0, 0.0: 0}
    with args.out.open("w", encoding="ascii", newline="\n") as f:
        f.write("game,result,fen\n")
        for i in range(args.games):
            seed = args.start_seed + i
            out = play_game(engine, seed, args.depth, args.max_plies, args.every)
            if out is None:
                continue
            result, fens = out
            games += 1
            counts[result] += 1
            for fen in fens:
                f.write(f"{seed},{result},{fen}\n")
            rows += len(fens)
            if (i + 1) % 25 == 0:
                print(
                    f"  {i + 1}/{args.games} games tried, {games} kept, {rows} positions",
                    flush=True,
                )
    print(
        f"{games} finished games (white wins {counts[1.0]}, draws {counts[0.5]}, "
        f"black wins {counts[0.0]}), {rows} positions, "
        f"{time.perf_counter() - start:.0f}s -> {args.out}"
    )
    if rows == 0:
        sys.exit("no positions generated")


if __name__ == "__main__":
    main()
