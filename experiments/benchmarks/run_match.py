"""Match runner: two engine presets play each other; reports W/D/L, score and an Elo estimate.

Presets (all use iterative deepening and a per-move time limit):
  p1  material, plain alpha-beta                                            (Phase 1)
  p2  PST, ordering, killers/history, transposition table, quiescence      (Phase 2)
  p3  p2 + PVS, null-move pruning, late move reductions                     (Phase 3)
  p4d p3 search with the tapered evaluator, hand-set weights                (Phase 4)
  p4  p3 search with the tapered evaluator, Texel-tuned weights             (Phase 4)
  p5  p4 + faster evaluation (bitboard features) and the evaluation cache    (Phase 5)
  p6  p5 search with the neural value network instead of the tuned evaluator (Phase 6)

Games start from a few seeded random opening moves (each opening is played with both colours),
and are cut off after --max-plies and adjudicated by material (>= 300 centipawns wins).
With a time limit the games depend on machine speed, so numbers differ a little between runs.

Usage:
    python experiments/benchmarks/run_match.py --a p3 --b p2 --games 8 --movetime 0.1
    python experiments/benchmarks/run_match.py --a p5 --b p3 --games 40 --workers 6
    python experiments/benchmarks/run_match.py --a p4 --b p3 --games 24 --depth 3
    (--depth fixes the search depth, so only the evaluation differs, not the speed)

Exit code 1 if engine A scores below --min-score.
"""

from __future__ import annotations

import argparse
import random
import sys
import time

import chess
from elo import elo_from_wdl

from chess_ai.engine import Engine
from chess_ai.evaluation.material import MaterialEvaluator
from chess_ai.types import SearchConfig

ADJUDICATE = 300

PRESETS: dict[str, dict[str, object]] = {
    "p1": {"evaluator": "material"},
    "p2": {
        "evaluator": "pst",
        "use_ordering": True,
        "use_heuristics": True,
        "use_tt": True,
        "use_quiescence": True,
    },
    "p3": {
        "evaluator": "pst",
        "use_ordering": True,
        "use_heuristics": True,
        "use_tt": True,
        "use_quiescence": True,
        "use_pvs": True,
        "use_null_move": True,
        "use_lmr": True,
    },
    "p4d": {
        "evaluator": "tapered",
        "use_ordering": True,
        "use_heuristics": True,
        "use_tt": True,
        "use_quiescence": True,
        "use_pvs": True,
        "use_null_move": True,
        "use_lmr": True,
    },
    "p4": {
        "evaluator": "tuned",
        "use_ordering": True,
        "use_heuristics": True,
        "use_tt": True,
        "use_quiescence": True,
        "use_pvs": True,
        "use_null_move": True,
        "use_lmr": True,
    },
    "p5": {
        "evaluator": "tuned",
        "use_ordering": True,
        "use_heuristics": True,
        "use_tt": True,
        "use_quiescence": True,
        "use_pvs": True,
        "use_null_move": True,
        "use_lmr": True,
        "use_eval_cache": True,
    },
    "p6": {
        "evaluator": "neural",
        "use_ordering": True,
        "use_heuristics": True,
        "use_tt": True,
        "use_quiescence": True,
        "use_pvs": True,
        "use_null_move": True,
        "use_lmr": True,
        "use_eval_cache": True,
    },
}


def make_engine(preset: str, max_depth: int = 40) -> Engine:
    return Engine(
        SearchConfig(
            max_depth=max_depth,
            use_iterative_deepening=True,
            tt_size_mb=16,
            **PRESETS[preset],  # type: ignore[arg-type]
        )
    )


def play(
    white: Engine,
    black: Engine,
    opening_seed: int,
    movetime: float,
    max_plies: int,
    depth: int | None = None,
) -> tuple[float, int]:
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
        if depth is None:
            move = engine.search(board, time_limit=movetime).best_move
        else:
            move = engine.search(board, depth=depth).best_move
        assert move is not None
        board.push(move)
        plies += 1
    if board.is_checkmate():
        return (0.0 if board.turn == chess.WHITE else 1.0), plies
    if board.is_game_over(claim_draw=True):
        return 0.5, plies
    lead = MaterialEvaluator().evaluate(board.copy())
    lead = lead if board.turn == chess.WHITE else -lead
    return (1.0 if lead >= ADJUDICATE else 0.0 if lead <= -ADJUDICATE else 0.5), plies


def play_task(
    a: str, b: str, game: int, movetime: float, max_plies: int, depth: int | None
) -> tuple[float, int, float]:
    """One game of A against B (A has White in even games). Top-level so a process pool can run it.

    Returns A's points, the number of plies and the seconds taken.
    """
    start = time.perf_counter()
    ea, eb = make_engine(a), make_engine(b)
    a_white = game % 2 == 0
    white, black = (ea, eb) if a_white else (eb, ea)
    result, plies = play(white, black, game // 2, movetime, max_plies, depth)
    points = result if a_white else 1.0 - result
    return points, plies, time.perf_counter() - start


def run_match(
    a: str,
    b: str,
    games: int,
    movetime: float,
    max_plies: int,
    verbose: bool = True,
    depth: int | None = None,
    workers: int = 1,
    first_game: int = 0,
) -> tuple[int, int, int]:
    """Play `games` games (numbered from first_game) and return A's wins, draws, losses."""
    wins = draws = losses = 0
    if verbose:
        limit = f"depth {depth}" if depth else f"{movetime}s per move"
        extra = f", {workers} processes" if workers > 1 else ""
        print(f"{a} vs {b}: {games} games, {limit}, up to {max_plies} plies{extra}")
        print(f"{'game':>4}{a + ' plays':>11}{'result':>9}{'plies':>7}{'seconds':>9}")
    numbers = range(first_game, first_game + games)
    args = [(a, b, g, movetime, max_plies, depth) for g in numbers]
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=workers) as pool:
            outcomes = pool.map(play_task, *zip(*args, strict=True))
            results = list(outcomes)
    else:
        results = [play_task(*t) for t in args]
    for g, (points, plies, seconds) in zip(numbers, results, strict=True):
        wins += points == 1.0
        draws += points == 0.5
        losses += points == 0.0
        if verbose:
            text = {1.0: "win", 0.5: "draw", 0.0: "loss"}[points]
            colour = "White" if g % 2 == 0 else "Black"
            print(f"{g - first_game + 1:>4}{colour:>11}{text:>9}{plies:>7}{seconds:>9.1f}")
    return wins, draws, losses


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--a", choices=PRESETS, default="p3")
    parser.add_argument("--b", choices=PRESETS, default="p2")
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--movetime", type=float, default=0.1)
    parser.add_argument(
        "--depth", type=int, default=None, help="fixed depth instead of a time limit"
    )
    parser.add_argument("--max-plies", type=int, default=80)
    parser.add_argument(
        "--workers", type=int, default=1, help="games played in parallel (processes)"
    )
    parser.add_argument("--min-score", type=float, default=0.0)
    args = parser.parse_args()

    w, d, loss = run_match(
        args.a,
        args.b,
        args.games,
        args.movetime,
        args.max_plies,
        depth=args.depth,
        workers=args.workers,
    )
    score = (w + 0.5 * d) / args.games
    diff, err = elo_from_wdl(w, d, loss)
    print(f"\n{args.a}: +{w} ={d} -{loss}  score {score:.0%}  Elo {diff:+.0f} +/- {err:.0f}")
    if score < args.min_score:
        print(f"FAIL: score {score:.0%} < {args.min_score:.0%}")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
