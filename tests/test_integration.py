"""Full games against a random mover (Phase 1, Step 7)."""

import random

import chess
import pytest

from chess_ai.engine import Engine
from chess_ai.types import SearchConfig


def play_vs_random(engine_color: chess.Color, depth: int, seed: int, max_plies: int = 300) -> str:
    rng = random.Random(seed)
    engine = Engine(SearchConfig(max_depth=depth))
    board = chess.Board()
    while not board.is_game_over(claim_draw=True) and board.ply() < max_plies:
        if board.turn == engine_color:
            move = engine.search(board).best_move
            assert move in board.legal_moves  # never an illegal move
        else:
            move = rng.choice(list(board.legal_moves))
        board.push(move)
    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        return "draw"
    return "win" if outcome.winner == engine_color else "loss"


def test_depth2_never_loses_to_random() -> None:
    results = [
        play_vs_random(chess.WHITE if seed % 2 == 0 else chess.BLACK, 2, seed) for seed in range(6)
    ]
    assert "loss" not in results
    assert "win" in results


@pytest.mark.slow
def test_depth3_beats_random_every_time() -> None:
    results = [
        play_vs_random(chess.WHITE if seed % 2 == 0 else chess.BLACK, 3, seed) for seed in range(20)
    ]
    assert results.count("win") == 20
